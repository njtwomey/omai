/**
 * Small helpers on plain numbers and number lists, used where tensors would be overkill: closeness tests in the numpy
 * sense, clamping, accurate summation (Kahan and pairwise), loop-based extrema and argmax that never spread into
 * `Math.max`, stable log-sum-exp and softmax, ranges, quantiles, means and variances, the stable argsort and the in-place
 * selection of order statistics that the rank and quantile code of the other domains share, bit counts and the term of
 * a penalty that may be infinite, with the few constants that more than one domain needs.
 */

import { OmaiError } from './errors.ts'

/**
 * The term a penalty adds: its weight times what it charges for, and zero when either is zero. An infinite weight is how
 * a fit is told to leave nothing of a coefficient, and the coefficient it has set to zero then costs nothing, where
 * `Infinity * 0` would give NaN.
 *
 * @param weight - The penalty weight.
 * @param amount - What it multiplies (a norm, an absolute value, a coefficient).
 * @returns `weight * amount`, or 0 when either is 0.
 * @example
 * ```ts
 * import { penaltyOf } from 'omai-engine/base'
 * penaltyOf(Number.POSITIVE_INFINITY, 0) // => 0
 * penaltyOf(2, 3) // => 6
 * ```
 */
export function penaltyOf(weight: number, amount: number): number {
  return weight === 0 || amount === 0 ? 0 : weight * amount
}

/** The Euler-Mascheroni constant, the limit of the harmonic sum minus the logarithm. */
export const EULER_GAMMA: number = 0.5772156649015329

/** The natural logarithm of 2 pi, the constant of the Gaussian log density (as `Math.log(2 * Math.PI)`). */
export const LOG_2PI: number = Math.log(2 * Math.PI)

/** Half the natural logarithm of 2 pi (as `0.5 * Math.log(2 * Math.PI)`): the standard normal log density at 0 is minus this. */
export const LOG_SQRT_2PI: number = 0.5 * Math.log(2 * Math.PI)

/**
 * Round to the nearest integer, halves to the even neighbour (numpy's `round`; `Math.round` takes halves up).
 *
 * @param x - The number.
 * @returns The rounded number (NaN and infinities pass through).
 * @example
 * ```ts
 * import { roundHalfEven } from 'omai-engine/base'
 * [roundHalfEven(0.5), roundHalfEven(1.5), roundHalfEven(2.5), roundHalfEven(-2.5)] // => [0, 2, 2, -2]
 * ```
 */
export function roundHalfEven(x: number): number {
  const r = Math.round(x)
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r
}

/**
 * Whether two numbers are close in the numpy sense: `|a - b| <= atol + rtol * |b|`. NaNs are never close; equal
 * infinities are.
 *
 * @param a - First number.
 * @param b - Second number (the reference).
 * @param rtol - Relative tolerance (default 1e-9; the tensor `allclose` follows numpy with 1e-5 and an `atol` of 1e-8).
 * @param atol - Absolute tolerance (default 0, so a number is never close to 0 unless it is 0).
 * @returns `true` when close.
 * @example
 * ```ts
 * import { isClose } from 'omai-engine/base'
 * isClose(0.1 + 0.2, 0.3) // => true
 * ```
 */
export function isClose(a: number, b: number, rtol = 1e-9, atol = 0): boolean {
  if (a === b) return true
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false
  return Math.abs(a - b) <= atol + rtol * Math.abs(b)
}

/**
 * Whether every pair of numbers is close (see {@link isClose}).
 *
 * @param a - First list.
 * @param b - Second list (the reference), of the same length.
 * @param rtol - Relative tolerance.
 * @param atol - Absolute tolerance.
 * @returns `true` when the lengths match and every pair is close.
 * @example
 * ```ts
 * import { allClose } from 'omai-engine/base'
 * allClose([1, 2], [1, 2 + 1e-12]) // => true
 * ```
 */
export function allClose(a: ArrayLike<number>, b: ArrayLike<number>, rtol = 1e-9, atol = 0): boolean {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (!isClose(a[i] ?? Number.NaN, b[i] ?? Number.NaN, rtol, atol)) return false
  return true
}

/**
 * Clamp a number to an interval. With `lo` above `hi` the result is `hi`, as numpy's `clip` gives (`min(max(x, lo), hi)`).
 *
 * @param x - The number.
 * @param lo - Lower bound.
 * @param hi - Upper bound.
 * @returns `x` limited to `[lo, hi]`.
 * @example
 * ```ts
 * import { clamp } from 'omai-engine/base'
 * clamp(5, 0, 1) // => 1
 * ```
 */
export function clamp(x: number, lo: number, hi: number): number {
  // `min(max(x, lo), hi)` as numpy's `clip`: with lo above hi the result is hi (NaN passes through).
  return x < lo ? Math.min(lo, hi) : Math.min(x, hi)
}

// 2^-64: a list scaled by it cannot overflow in a partial sum unless the true sum does, and the scaling is exact.
const SUM_SCALE = 2 ** -64

/** The sum of finite numbers whose partial sum overflowed: summed after an exact scaling by 2^-64 and scaled back. */
function rescaledSum(xs: ArrayLike<number>, sum: (ys: ArrayLike<number>) => number): number {
  return sum(Array.from(xs, (x) => x * SUM_SCALE)) / SUM_SCALE
}

/**
 * Kahan-compensated sum, accurate to a few ulps whatever the length.
 *
 * @param xs - The numbers.
 * @returns Their sum.
 * @example
 * ```ts
 * import { kahanSum } from 'omai-engine/base'
 * kahanSum([1e16, 1, -1e16]) // => 1
 * ```
 */
export function kahanSum(xs: ArrayLike<number>): number {
  let sum = 0
  let c = 0
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i] ?? 0
    const t = sum + x
    // Neumaier's variant also handles terms larger than the running sum. An overflow or an infinity has no error to
    // recover (and would turn the compensation into NaN), so the sum carries it on as it is.
    if (Number.isFinite(t)) c += Math.abs(sum) >= Math.abs(x) ? sum - t + x : x - t + sum
    sum = t
  }
  if (!Number.isFinite(sum) && allFinite(xs)) return rescaledSum(xs, kahanSum)
  return Number.isFinite(sum) ? sum + c : sum
}

// numpy's blocked pairwise sum (`pairwise_sum` of numpy/_core/src/umath/loops_utils.h.src), term for term: fewer than 8 terms are
// added one after the other; up to 128 terms go into eight running sums (every eighth term to one of them, the stragglers
// after the others are combined); more are split in two at half the count rounded down to a multiple of 8, and the halves
// summed the same way and added. The error grows like log n instead of n, and the eight independent chains of additions run
// about twice as fast as one. The sums are the same as numpy's `sum` of a contiguous float64 array, bit for bit.
const PAIRWISE_BLOCK = 128

/** The generic copy of {@link pairwiseSumRange}: any array-like of numbers (a missing entry counts as 0). */
function pairwiseBlock(xs: ArrayLike<number>, lo: number, n: number): number {
  if (n < 8) {
    let s = 0
    for (let i = 0; i < n; i++) s += xs[lo + i] ?? 0
    return s
  }
  if (n <= PAIRWISE_BLOCK) {
    let r0 = xs[lo] ?? 0
    let r1 = xs[lo + 1] ?? 0
    let r2 = xs[lo + 2] ?? 0
    let r3 = xs[lo + 3] ?? 0
    let r4 = xs[lo + 4] ?? 0
    let r5 = xs[lo + 5] ?? 0
    let r6 = xs[lo + 6] ?? 0
    let r7 = xs[lo + 7] ?? 0
    const end = n - (n % 8)
    let i = 8
    for (; i < end; i += 8) {
      const p = lo + i
      r0 += xs[p] ?? 0
      r1 += xs[p + 1] ?? 0
      r2 += xs[p + 2] ?? 0
      r3 += xs[p + 3] ?? 0
      r4 += xs[p + 4] ?? 0
      r5 += xs[p + 5] ?? 0
      r6 += xs[p + 6] ?? 0
      r7 += xs[p + 7] ?? 0
    }
    let s = r0 + r1 + (r2 + r3) + (r4 + r5 + (r6 + r7))
    for (; i < n; i++) s += xs[lo + i] ?? 0
    return s
  }
  let half = Math.floor(n / 2)
  half -= half % 8
  return pairwiseBlock(xs, lo, half) + pairwiseBlock(xs, lo + half, n - half)
}

/** {@link pairwiseBlock} for float64 storage only: the same additions in the same order, kept to one array type (see {@link pairwiseSumRange}). */
function pairwiseBlock64(xs: Float64Array, lo: number, n: number): number {
  if (n < 8) {
    let s = 0
    for (let i = 0; i < n; i++) s += xs[lo + i] as number
    return s
  }
  if (n <= PAIRWISE_BLOCK) {
    let r0 = xs[lo] as number
    let r1 = xs[lo + 1] as number
    let r2 = xs[lo + 2] as number
    let r3 = xs[lo + 3] as number
    let r4 = xs[lo + 4] as number
    let r5 = xs[lo + 5] as number
    let r6 = xs[lo + 6] as number
    let r7 = xs[lo + 7] as number
    const end = n - (n % 8)
    let i = 8
    for (; i < end; i += 8) {
      const p = lo + i
      r0 += xs[p] as number
      r1 += xs[p + 1] as number
      r2 += xs[p + 2] as number
      r3 += xs[p + 3] as number
      r4 += xs[p + 4] as number
      r5 += xs[p + 5] as number
      r6 += xs[p + 6] as number
      r7 += xs[p + 7] as number
    }
    let s = r0 + r1 + (r2 + r3) + (r4 + r5 + (r6 + r7))
    for (; i < n; i++) s += xs[lo + i] as number
    return s
  }
  let half = Math.floor(n / 2)
  half -= half % 8
  return pairwiseBlock64(xs, lo, half) + pairwiseBlock64(xs, lo + half, n - half)
}

/**
 * Pairwise (cascade) summation of `n` consecutive elements of a float64 array from `start`, in numpy's blocked scheme (the
 * sum of numpy's `np.sum` of a contiguous float64 array, bit for bit): rounding error grows like O(log n) rather than O(n), and
 * the eight running sums of each block of 128 make it about twice as fast as a plain loop. This is the kernel behind the tensor
 * `sum`, `mean`, `variance` and the norms along a contiguous axis, and behind {@link pairwiseSum} for a `Float64Array`. A
 * sum that must not depend on this order (a fixed-order dot product) is a loop of its own, as `ddot` in
 * `numerics/linalg/blas`. It is a copy of {@link pairwiseSum}'s loop for one array type on purpose: the same function called with
 * a `Float64Array`, a `Float32Array` and an `Array` runs about ten times slower than with one.
 *
 * @param xs - The values.
 * @param start - Index of the first element (default 0).
 * @param n - How many elements to add (default: the rest of `xs`).
 * @returns The sum, `+0` for no elements and for elements that are all `-0` (a sum starts from `0`, as numpy's).
 * @example
 * ```ts
 * import { pairwiseSumRange } from 'omai-engine/base'
 * pairwiseSumRange(Float64Array.of(1, 2, 3, 4, 5, 6), 1, 3) // => 9
 * ```
 */
export function pairwiseSumRange(xs: Float64Array, start = 0, n: number = xs.length - start): number {
  // + 0: a sum of negative zeros is +0, as it is from the identity 0 in numpy and in the loops this replaces.
  return pairwiseBlock64(xs, start, n) + 0
}

/**
 * Pairwise (cascade) summation in numpy's blocked scheme (see {@link pairwiseSumRange}): rounding error grows like O(log n)
 * rather than O(n).
 *
 * @param xs - The numbers.
 * @returns Their sum.
 * @example
 * ```ts
 * import { pairwiseSum } from 'omai-engine/base'
 * pairwiseSum([1, 2, 3, 4]) // => 10
 * ```
 */
export function pairwiseSum(xs: ArrayLike<number>): number {
  const sum = xs instanceof Float64Array ? pairwiseSumRange(xs) : pairwiseBlock(xs, 0, xs.length) + 0
  return !Number.isFinite(sum) && allFinite(xs) ? rescaledSum(xs, pairwiseSum) : sum
}

/**
 * Maximum of a list by a loop (never spreading into `Math.max`, which fails on long arrays).
 *
 * @param xs - The numbers.
 * @returns The maximum, `-Infinity` for an empty list, `NaN` if any element is NaN.
 * @example
 * ```ts
 * import { maxOf } from 'omai-engine/base'
 * maxOf([3, 9, 2]) // => 9
 * ```
 */
export function maxOf(xs: ArrayLike<number>): number {
  let m = -Infinity
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i] ?? Number.NaN
    if (Number.isNaN(x)) return Number.NaN
    if (x > m) m = x
  }
  return m
}

/**
 * Minimum of a list by a loop.
 *
 * @param xs - The numbers.
 * @returns The minimum, `Infinity` for an empty list, `NaN` if any element is NaN.
 * @example
 * ```ts
 * import { minOf } from 'omai-engine/base'
 * minOf([3, 9, 2]) // => 2
 * ```
 */
export function minOf(xs: ArrayLike<number>): number {
  let m = Infinity
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i] ?? Number.NaN
    if (Number.isNaN(x)) return Number.NaN
    if (x < m) m = x
  }
  return m
}

/**
 * log(sum exp(x_i)) of a list, computed stably by shifting by the maximum (the number-array kernel behind log-domain
 * algorithms; differentiable code uses the tensor `logsumexp`).
 *
 * @param xs - The numbers.
 * @returns The log-sum-exp, `-Infinity` for an empty list or all `-Infinity`, `NaN` if any element is NaN.
 * @example
 * ```ts
 * import { logSumExpOf } from 'omai-engine/base'
 * logSumExpOf([1000, 1000]) === 1000 + Math.LN2 // => true
 * // log(1 + exp(-40)) keeps its relative accuracy.
 * Math.abs(logSumExpOf([0, -40]) / 4.248354255291589e-18 - 1) < 1e-12 // => true
 * ```
 */
export function logSumExpOf(xs: ArrayLike<number>): number {
  const m = maxOf(xs)
  if (Number.isNaN(m) || m === -Infinity) return m
  if (m === Infinity) return Infinity
  let s = 0
  // The terms other than the first maximum (which is exp(0) = 1): when they are small, log1p of their sum keeps the
  // relative accuracy of a result next to m, where log(1 + tiny) is 0.
  let others = 0
  let seenMax = false
  for (let i = 0; i < xs.length; i++) {
    const e = Math.exp((xs[i] ?? 0) - m)
    s += e
    if (!seenMax && xs[i] === m) seenMax = true
    else others += e
  }
  return others < 0.01 ? m + Math.log1p(others) : m + Math.log(s)
}

/**
 * Index of the first maximum of a list. A NaN wins, as in {@link maxOf} and numpy's `argmax`: the index of the first NaN
 * is returned, so `xs[argmaxOf(xs)]` is always `maxOf(xs)`.
 *
 * @param xs - The numbers.
 * @returns The index, or -1 for an empty list.
 * @example
 * ```ts
 * import { argmaxOf } from 'omai-engine/base'
 * argmaxOf([3, 9, 9, 2]) // => 1
 * ```
 */
export function argmaxOf(xs: ArrayLike<number>): number {
  let best = -1
  let m = -Infinity
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i] ?? -Infinity
    if (Number.isNaN(x)) return i
    if (best === -1 || x > m) {
      best = i
      m = x
    }
  }
  return best
}

/**
 * Index of the largest element that is a number: a NaN is passed over, where {@link argmaxOf} returns it. For ranking
 * candidates of which some have no score.
 *
 * @param xs - The numbers.
 * @returns The index of the first such maximum, or -1 when no element is a number.
 * @example
 * ```ts
 * import { nanArgmaxOf } from 'omai-engine/base'
 * nanArgmaxOf([Number.NaN, 3, 9, 9]) // => 2
 * nanArgmaxOf([Number.NaN]) // => -1
 * ```
 */
export function nanArgmaxOf(xs: ArrayLike<number>): number {
  let best = -1
  let m = -Infinity
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i] ?? Number.NaN
    if (!Number.isNaN(x) && (best === -1 || x > m)) {
      best = i
      m = x
    }
  }
  return best
}

/**
 * Whether `a` ranks above `b` when higher is better and a NaN ranks below every number, `-Infinity` included: the
 * test that lets a score replace a best that is not a number.
 *
 * @param a - The new score.
 * @param b - The score to beat.
 * @returns True when `a > b`, or `a` is a number and `b` is not.
 * @example
 * ```ts
 * import { beats } from 'omai-engine/base'
 * beats(-Infinity, Number.NaN) // => true
 * beats(Number.NaN, 0) // => false
 * ```
 */
export function beats(a: number, b: number): boolean {
  return a > b || (Number.isNaN(b) && !Number.isNaN(a))
}

/**
 * Index of the first minimum of a list. A NaN wins, as in {@link minOf} and numpy's `argmin`: the index of the first NaN
 * is returned.
 *
 * @param xs - The numbers.
 * @returns The index, or -1 for an empty list.
 * @example
 * ```ts
 * import { argminOf } from 'omai-engine/base'
 * argminOf([3, 1, 1, 2]) // => 1
 * ```
 */
export function argminOf(xs: ArrayLike<number>): number {
  let best = -1
  let m = Infinity
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i] ?? Infinity
    if (Number.isNaN(x)) return i
    if (best === -1 || x < m) {
      best = i
      m = x
    }
  }
  return best
}

/**
 * Indices of the `k` largest entries of a list, largest first, ties to the smaller index (the order of a stable sort by
 * decreasing value), in one pass that keeps the best `k` so far: O(n k) where sorting all the indices is O(n log n). A NaN
 * ranks above every number, as in {@link argmaxOf}, so the first index is always `argmaxOf(xs)`.
 *
 * @param xs - The numbers.
 * @param k - How many indices (at most the length of the list).
 * @returns The indices, best first.
 * @example
 * ```ts
 * import { argTopKOf } from 'omai-engine/base'
 * argTopKOf([3, 9, 2, 9, 5], 3) // => [1, 3, 4]
 * ```
 */
export function argTopKOf(xs: ArrayLike<number>, k: number): number[] {
  const count = Math.max(0, Math.min(Math.floor(k), xs.length))
  const top: number[] = []
  if (count === 0) return top
  // x ranks before y (y at a smaller index): larger, or NaN over a number.
  const before = (x: number, y: number): boolean => x > y || (Number.isNaN(x) && !Number.isNaN(y))
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i] as number
    let at = top.length
    if (at === count) {
      if (!before(x, xs[top[count - 1] as number] as number)) continue
      at = count - 1
    }
    while (at > 0 && before(x, xs[top[at - 1] as number] as number)) {
      top[at] = top[at - 1] as number
      at--
    }
    top[at] = i
  }
  return top
}

/** Runs of this many entries are insertion-sorted before the merges of {@link sortIdsByKey}. */
const SORT_RUN = 16

/**
 * Sort the first `m` entries of `ids` by `keys[id]`, ascending and stably: a bottom-up merge sort of an `Int32Array`
 * (insertion-sorted runs of 16, then merges that take the left entry on a tie), the kernel under {@link argsortOf} and the
 * tensor `argsort`. Equal keys keep the order they had in `ids`, so +0 and -0 count as equal; the keys of those entries must
 * hold no NaN. The result is the order `Array.prototype.sort` gives with the comparator `(a, b) => keys[a] - keys[b]`
 * (also stable), 2.7 to 5 times faster (1e5 keys: 14 ms against 38 ms).
 *
 * @param keys - The key of every id.
 * @param ids - The ids to sort (the first `m` entries; rearranged).
 * @param m - How many ids.
 * @param scratch - Working space of at least `m` entries.
 * @returns The array that holds the sorted ids in its first `m` entries: `ids` or `scratch`.
 * @example
 * ```ts
 * import { sortIdsByKey } from 'omai-engine/base'
 * const keys = Float64Array.of(3, 1, 2, 1)
 * const sorted = sortIdsByKey(keys, Int32Array.of(0, 1, 2, 3), 4, new Int32Array(4))
 * Array.from(sorted.subarray(0, 4)) // => [1, 3, 2, 0]
 * ```
 */
export function sortIdsByKey(keys: Float64Array, ids: Int32Array, m: number, scratch: Int32Array): Int32Array {
  for (let lo = 0; lo < m; lo += SORT_RUN) {
    const hi = Math.min(lo + SORT_RUN, m)
    for (let i = lo + 1; i < hi; i++) {
      const id = ids[i] as number
      const key = keys[id] as number
      let j = i - 1
      while (j >= lo && (keys[ids[j] as number] as number) > key) {
        ids[j + 1] = ids[j] as number
        j--
      }
      ids[j + 1] = id
    }
  }
  let src = ids
  let dst = scratch
  for (let width = SORT_RUN; width < m; width *= 2) {
    for (let lo = 0; lo < m; lo += 2 * width) {
      const mid = Math.min(lo + width, m)
      const hi = Math.min(lo + 2 * width, m)
      let i = lo
      let j = mid
      let o = lo
      while (i < mid && j < hi) {
        const a = src[i] as number
        const b = src[j] as number
        // Strictly less: on a tie the left one (the earlier position) goes first.
        if ((keys[b] as number) < (keys[a] as number)) {
          dst[o] = b
          j++
        } else {
          dst[o] = a
          i++
        }
        o++
      }
      for (; i < mid; i++, o++) dst[o] = src[i] as number
      for (; j < hi; j++, o++) dst[o] = src[j] as number
    }
    const t = src
    src = dst
    dst = t
  }
  return src
}

/**
 * The indices that sort a list ascending, stably (equal values keep their order, +0 and -0 count as equal) and with the NaN
 * entries last, in their own order, as numpy's `argsort`: the plain-list twin of the tensor `argsort`, 2.7 to 5 times faster
 * than sorting an index array with a comparator (1e5 values: 14 ms against 38 ms).
 *
 * @param xs - The numbers.
 * @returns The sorting indices, one per entry.
 * @example
 * ```ts
 * import { argsortOf } from 'omai-engine/base'
 * Array.from(argsortOf([3, 1, 2, 1])) // => [1, 3, 2, 0]
 * Array.from(argsortOf([2, Number.NaN, 1])) // => [2, 0, 1]
 * ```
 */
export function argsortOf(xs: ArrayLike<number>): Int32Array {
  const n = xs.length
  const keys = xs instanceof Float64Array ? xs : Float64Array.from(xs)
  const ids = new Int32Array(n)
  let m = 0
  for (let i = 0; i < n; i++) {
    if (!Number.isNaN(keys[i])) ids[m++] = i
  }
  const sorted = sortIdsByKey(keys, ids, m, new Int32Array(n))
  for (let i = 0, at = m; at < n; i++) {
    if (Number.isNaN(keys[i])) sorted[at++] = i
  }
  return sorted
}

/** Lists of at most this many entries are finished by insertion sort inside {@link selectInPlace}. */
const SELECT_RUN = 16

/** More positions than this are settled by sorting the whole list: that many partitions cost as much. */
const SELECT_MAX_POSITIONS = 8

/** Lists shorter than this are sorted: selection starts to win at about fifty entries. */
const SELECT_MIN_LENGTH = 48

/**
 * Rearrange a list in place so that the entries at the given positions are exactly those a full ascending sort puts there
 * (`Float64Array.prototype.sort`: -0 before +0, NaN last), without sorting the rest: a quickselect over all the positions at
 * once, linear in the length for a few positions where a sort costs n log n (1e5 values: about 1 ms against 7 ms). The other
 * entries end up in no useful order. A list with a NaN or a negative zero is sorted in full, because a comparison selection
 * cannot place those exactly as the sort does, and so is a short list (under 48 entries) or a call with many positions.
 *
 * @param xs - The numbers (rearranged).
 * @param positions - The positions to settle, integers in [0, length) in any order, repeats allowed.
 * @returns `xs`.
 * @throws OmaiError with code `value` for a position that is not an integer in [0, length).
 * @example
 * ```ts
 * import { selectInPlace } from 'omai-engine/base'
 * const xs = selectInPlace(Float64Array.of(9, 2, 7, 4, 5, 1, 8), [3])
 * xs[3] // => 5
 * ```
 */
export function selectInPlace(xs: Float64Array, positions: readonly number[]): Float64Array {
  const n = xs.length
  for (const p of positions) {
    if (!(Number.isInteger(p) && p >= 0 && p < n)) {
      throw new OmaiError('value', `selectInPlace: position ${p} is not an integer in [0, ${n})`)
    }
  }
  if (positions.length === 0) return xs
  // Short lists and many positions: the sort is as fast.
  if (n < SELECT_MIN_LENGTH || positions.length > SELECT_MAX_POSITIONS) {
    xs.sort()
    return xs
  }
  for (let i = 0; i < n; i++) {
    const v = xs[i] as number
    if (Number.isNaN(v) || (v === 0 && 1 / v < 0)) {
      xs.sort()
      return xs
    }
  }
  const ks: number[] = []
  for (const p of positions) {
    let at = ks.length
    while (at > 0 && (ks[at - 1] as number) > p) at--
    if ((ks[at - 1] as number | undefined) !== p) ks.splice(at, 0, p)
  }
  // As many partitions down one path as a balanced selection needs, twice over, then the sort takes the range.
  selectRange(xs, ks, 0, ks.length, 0, n - 1, 2 * Math.ceil(Math.log2(n + 1)) + 4)
  return xs
}

/** Settle `ks[from..to)` (sorted, all inside [lo, hi]) in `x` by partitions around a median-of-three pivot. */
function selectRange(
  x: Float64Array,
  ks: readonly number[],
  from: number,
  to: number,
  lo0: number,
  hi0: number,
  budget: number,
): void {
  let lo = lo0
  const hi = hi0
  let a = from
  let left = budget
  while (a < to && hi - lo >= SELECT_RUN) {
    if (left-- <= 0) {
      x.subarray(lo, hi + 1).sort()
      return
    }
    const x0 = x[lo] as number
    const x1 = x[(lo + hi) >>> 1] as number
    const x2 = x[hi] as number
    const p = Math.max(Math.min(x0, x1), Math.min(Math.max(x0, x1), x2))
    let i = lo
    let j = hi
    while (i <= j) {
      while ((x[i] as number) < p) i++
      while ((x[j] as number) > p) j--
      if (i <= j) {
        const t = x[i] as number
        x[i] = x[j] as number
        x[j] = t
        i++
        j--
      }
    }
    // Now x[lo..j] <= p <= x[i..hi], and anything between j and i equals p, so it is where the sort puts it.
    let b = a
    while (b < to && (ks[b] as number) <= j) b++
    let c = b
    while (c < to && (ks[c] as number) < i) c++
    if (b > a) selectRange(x, ks, a, b, lo, j, left)
    a = c
    lo = i
  }
  if (a >= to) return
  for (let i = lo + 1; i <= hi; i++) {
    const v = x[i] as number
    let j = i - 1
    while (j >= lo && (x[j] as number) > v) {
      x[j + 1] = x[j] as number
      j--
    }
    x[j + 1] = v
  }
}

// The exact integer product in a BigInt, converted once: `Number(bigint)` rounds to nearest, so every entry is the correctly
// rounded n! (a running product of doubles was off by up to 7.7e-16 relative above 22!).
const FACTORIALS: number[] = [1]
for (let i = 1, exact = 1n; i <= 170; i++) {
  exact *= BigInt(i)
  FACTORIALS.push(Number(exact))
}

/**
 * n! as a double, correctly rounded (exact up to 22!; the table is the exact integer product converted to the nearest
 * double).
 *
 * @param n - A non-negative integer.
 * @returns n!, `Infinity` above 170 and `NaN` for a negative or non-integer argument.
 * @example
 * ```ts
 * import { factorialOf } from 'omai-engine/base'
 * factorialOf(5) // => 120
 * ```
 */
export function factorialOf(n: number): number {
  if (!Number.isInteger(n) || n < 0) return Number.NaN
  return n > 170 ? Infinity : (FACTORIALS[n] ?? Infinity)
}

/**
 * The greatest common divisor of two integers, by Euclid's algorithm (non-negative; the gcd of 0 and 0 is 0).
 *
 * @param a - An integer.
 * @param b - An integer.
 * @returns The gcd.
 * @example
 * ```ts
 * import { gcdOf } from 'omai-engine/base'
 * gcdOf(12, -18) // => 6
 * ```
 */
export function gcdOf(a: number, b: number): number {
  let x = Math.abs(a)
  let y = Math.abs(b)
  while (y) [x, y] = [y, x % y]
  return x
}

/**
 * The logistic function 1 / (1 + exp(-x)), evaluated from the side where the exponential cannot overflow, so it is
 * accurate in both tails.
 *
 * @param x - The argument.
 * @returns The logistic of `x`, in [0, 1].
 * @example
 * ```ts
 * import { sigmoidOf } from 'omai-engine/base'
 * sigmoidOf(0) // => 0.5
 * ```
 */
export function sigmoidOf(x: number): number {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x))
}

/**
 * Whether every entry of a list is finite (a missing entry is not).
 *
 * @param xs - The numbers.
 * @returns `true` for an empty list and when no entry is NaN or infinite.
 * @example
 * ```ts
 * import { allFinite } from 'omai-engine/base'
 * allFinite([1, 2, 3]) // => true
 * allFinite([1, Infinity]) // => false
 * ```
 */
export function allFinite(xs: ArrayLike<number>): boolean {
  for (let i = 0; i < xs.length; i++) if (!Number.isFinite(xs[i] ?? Number.NaN)) return false
  return true
}

/**
 * The numbers `start, start + step, ...` below `stop` (above it for a negative step): `ceil((stop - start) / step)` of them, each
 * computed as `start + i * step`, as numpy's `arange` does.
 *
 * @param start - First value (or the stop when it is the only argument).
 * @param stop - Exclusive end.
 * @param step - Spacing (default 1).
 * @returns The list.
 * @throws OmaiError with code `value` for a zero or NaN `step` or a non-finite bound (the tensor `arange` does the same).
 * @example
 * ```ts
 * import { range } from 'omai-engine/base'
 * range(4) // => [0, 1, 2, 3]
 * range(1, 7, 2) // => [1, 3, 5]
 * ```
 */
export function range(start: number, stop?: number, step = 1): number[] {
  if (step === 0 || Number.isNaN(step)) throw new OmaiError('value', `range: step must be non-zero, got ${step}`)
  const [lo, hi] = stop === undefined ? [0, start] : [start, stop]
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || !Number.isFinite(step)) {
    throw new OmaiError('value', `range: start and stop must be finite, got ${lo} and ${hi} (and a finite step)`)
  }
  // The count as numpy's `arange` takes it, and the values as `lo + i * step` (a loop that adds the step accumulates rounding
  // and, for `range(0, 1, 0.1)`, returned 11 values with the last just below 1).
  const count = Math.max(0, Math.ceil((hi - lo) / step))
  const out: number[] = []
  for (let i = 0; i < count; i++) out.push(lo + i * step)
  return out
}

/**
 * n evenly spaced numbers from start to stop inclusive (numpy.linspace on plain numbers); the last equals stop exactly.
 *
 * @param start - First value.
 * @param stop - Last value.
 * @param n - Count (default 50).
 * @returns The list.
 * @example
 * ```ts
 * import { linspaceNumbers } from 'omai-engine/base'
 * linspaceNumbers(0, 1, 5) // => [0, 0.25, 0.5, 0.75, 1]
 * ```
 */
export function linspaceNumbers(start: number, stop: number, n = 50): number[] {
  if (!Number.isInteger(n) || n < 0) {
    throw new OmaiError('value', `linspaceNumbers: n must be a non-negative integer, got ${n}`)
  }
  if (n === 0) return []
  if (n === 1) return [start]
  const step = (stop - start) / (n - 1)
  return Array.from({ length: n }, (_, i) => (i === n - 1 ? stop : start + i * step))
}

/**
 * The softmax of a list of log-weights: `exp(xs) / sum(exp(xs))`, computed stably. A list of all `-Infinity` gives
 * NaN, as the tensor `softmax` does.
 *
 * @param xs - Unnormalised log probabilities.
 * @returns Probabilities summing to one.
 * @example
 * ```ts
 * import { softmaxOf } from 'omai-engine/base'
 * softmaxOf([0, 0]) // => [0.5, 0.5]
 * ```
 */
export function softmaxOf(xs: ArrayLike<number>): number[] {
  const z = logSumExpOf(xs)
  return Array.from(xs as ArrayLike<number>, (x) => Math.exp(x - z))
}

/**
 * Whole numbers that add up to `total` from real quotas, by the largest remainder method (Hamilton's): every quota is
 * rounded down, then the units left over go to the largest fractional parts, ties to the earlier entry. Stratified
 * splits and class-proportional samples use it to turn shares into row counts.
 *
 * @param quotas - The real share of each entry (they should add up to about `total`).
 * @param total - The whole number the result adds up to.
 * @returns One whole number per quota.
 * @example
 * ```ts
 * import { largestRemainder } from 'omai-engine/base'
 * largestRemainder([3.4, 3.3, 3.3], 10) // => [4, 3, 3]
 * largestRemainder([2.5, 2.5], 5) // => [3, 2]
 * ```
 */
export function largestRemainder(quotas: readonly number[], total: number): number[] {
  const out = quotas.map(Math.floor)
  let left = total - out.reduce((a, b) => a + b, 0)
  const order = quotas.map((v, j) => [v - Math.floor(v), j] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1])
  for (const [, j] of order) {
    if (left <= 0) break
    out[j] = (out[j] ?? 0) + 1
    left--
  }
  return out
}

/**
 * The `q` quantile of a list with linear interpolation between order statistics (numpy.quantile's default `linear`
 * method). The input is not modified.
 *
 * @param xs - The numbers (NaN entries make the result NaN).
 * @param q - The level in [0, 1].
 * @returns The quantile, `NaN` for an empty list.
 * @throws OmaiError with code `value` unless `q` is in [0, 1].
 * @example
 * ```ts
 * import { quantileOf } from 'omai-engine/base'
 * quantileOf([4, 1, 3, 2], 0.5) // => 2.5
 * quantileOf([1, 2, 3, 4, 5], 0.25) // => 2
 * quantileOf([1, 2, Infinity], 0.5) // => 2
 * ```
 */
export function quantileOf(xs: ArrayLike<number>, q: number): number {
  if (!(q >= 0 && q <= 1)) throw new OmaiError('value', `quantileOf: q must be in [0, 1], got ${q}`)
  const n = xs.length
  if (n === 0) return Number.NaN
  const sorted = Float64Array.from(xs as ArrayLike<number>)
  for (const v of sorted) if (Number.isNaN(v)) return Number.NaN
  selectInPlace(sorted, quantilePositions(n, q))
  return quantileSorted(sorted, q)
}

/** Options of {@link quantilesOf}. */
export interface QuantilesOptions {
  /**
   * The list is already in ascending order (as `Float64Array.prototype.sort` leaves it, -0 before +0), so it is read in
   * place instead of copied and sorted (default `false`). Unsorted input gives meaningless quantiles.
   */
  readonly sorted?: boolean
}

/**
 * Several quantiles of one list with linear interpolation (numpy.quantile's default `linear` method), in one pass over the
 * list: each level gives exactly what {@link quantileOf} gives for it, but the order statistics of all the levels are found
 * together (by selection, or by one sort for many levels) instead of once per level. The input is not modified.
 *
 * @param xs - The numbers (NaN entries make every quantile NaN).
 * @param qs - The levels, each in [0, 1].
 * @param options - `sorted`: the list is already in ascending order.
 * @returns One quantile per level, in the order of `qs`; `NaN` for an empty list.
 * @throws OmaiError with code `value` unless every level is in [0, 1].
 * @example
 * ```ts
 * import { quantilesOf } from 'omai-engine/base'
 * quantilesOf([4, 1, 3, 2, 5], [0.25, 0.5, 0.75]) // => [2, 3, 4]
 * quantilesOf([1, 2, 3, 4], [0, 0.5, 1], { sorted: true }) // => [1, 2.5, 4]
 * ```
 */
export function quantilesOf(xs: ArrayLike<number>, qs: readonly number[], options: QuantilesOptions = {}): number[] {
  for (const q of qs)
    if (!(q >= 0 && q <= 1)) throw new OmaiError('value', `quantilesOf: q must be in [0, 1], got ${q}`)
  const n = xs.length
  if (n === 0) return qs.map(() => Number.NaN)
  const copy = options.sorted === true ? undefined : Float64Array.from(xs)
  const sorted: ArrayLike<number> = copy ?? xs
  for (let i = 0; i < n; i++) if (Number.isNaN(sorted[i])) return qs.map(() => Number.NaN)
  if (copy !== undefined)
    selectInPlace(
      copy,
      qs.flatMap((q) => quantilePositions(n, q)),
    )
  return qs.map((q) => quantileSorted(sorted, q))
}

/** The two order statistics (positions in the ascending list) that the linear-interpolation quantile of level `q` reads. */
function quantilePositions(n: number, q: number): [number, number] {
  const lo = Math.floor((n - 1) * q)
  return [lo, Math.min(n - 1, lo + 1)]
}

/** The `q` quantile of a non-empty, NaN-free list in ascending order (linear interpolation between order statistics). */
function quantileSorted(sorted: ArrayLike<number>, q: number): number {
  const n = sorted.length
  const [lo, hi] = quantilePositions(n, q)
  const a = sorted[lo] ?? Number.NaN
  const b = sorted[hi] ?? Number.NaN
  const t = (n - 1) * q - lo
  if (t === 0 || a === b) return a
  // Next to an infinity the difference b - a is not a step (0 * Infinity and Infinity - Infinity are NaN): the quantile
  // between -Infinity and a number is -Infinity, and between a number and Infinity it is Infinity.
  if (!Number.isFinite(a) || !Number.isFinite(b))
    return a === -Infinity && b === Infinity ? Number.NaN : a === -Infinity ? a : b
  const d = b - a
  return Number.isFinite(d) ? a + t * d : a * (1 - t) + b * t
}

/**
 * log(exp(a) + exp(b)) on plain numbers, without overflow (numpy.logaddexp for scalars; the tensor op is
 * `numerics/special` `logaddexp`).
 *
 * @param a - First log value.
 * @param b - Second log value.
 * @returns The log of the sum; `-Infinity` when both are `-Infinity`.
 * @example
 * ```ts
 * import { logAddExp } from 'omai-engine/base'
 * logAddExp(0, 0) === Math.LN2 // => true
 * logAddExp(-Infinity, 2) // => 2
 * ```
 */
export function logAddExp(a: number, b: number): number {
  if (a === Number.NEGATIVE_INFINITY) return b
  if (b === Number.NEGATIVE_INFINITY) return a
  if (a === Number.POSITIVE_INFINITY || b === Number.POSITIVE_INFINITY) return Number.POSITIVE_INFINITY
  return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b))
}

/**
 * A flat row-major array as `n` rows of `d` numbers (an entry past the end of the array reads as 0).
 *
 * @param flat - The entries, row by row.
 * @param n - The number of rows.
 * @param d - The number of columns.
 * @returns The rows, as new arrays.
 * @example
 * ```ts
 * import { toRows } from 'omai-engine/base'
 * toRows([1, 2, 3, 4, 5, 6], 2, 3) // => [[1, 2, 3], [4, 5, 6]]
 * ```
 */
export function toRows(flat: ArrayLike<number>, n: number, d: number): number[][] {
  // Plain loops into sized arrays (nested `Array.from` with a closure per value was 50 times slower). The counts are read
  // as `Array.from` reads a length (truncated, at least 0), and a count no array can have throws the same RangeError.
  const rows = Math.max(0, Math.trunc(n) || 0)
  const cols = Math.max(0, Math.trunc(d) || 0)
  const out = new Array<number[]>(rows)
  for (let i = 0; i < rows; i++) {
    const row = new Array<number>(cols)
    for (let j = 0; j < cols; j++) row[j] = flat[i * d + j] ?? 0
    out[i] = row
  }
  return out
}

/**
 * Arithmetic mean of a list (pairwise summation), `NaN` for an empty list.
 *
 * @param xs - The numbers.
 * @returns The mean.
 * @example
 * ```ts
 * import { meanOf } from 'omai-engine/base'
 * meanOf([1, 2, 6]) // => 3
 * meanOf([1e308, 1e308]) // => 1e308
 * ```
 */
export function meanOf(xs: ArrayLike<number>): number {
  if (xs.length === 0) return Number.NaN
  const sum = pairwiseSum(xs)
  // The sum of finite numbers can overflow although their mean cannot: sum the halves scaled by 2^-64 instead.
  if (!Number.isFinite(sum) && allFinite(xs))
    return pairwiseSum(Array.from(xs, (x) => x * SUM_SCALE)) / xs.length / SUM_SCALE
  return sum / xs.length
}

/**
 * Variance of a list about its mean, dividing by `n - ddof` (numpy's `var`), `NaN` when `n <= ddof` (the kernels on
 * plain numbers return `NaN` for degenerate input; the tensor `variance` throws).
 *
 * @param xs - The numbers.
 * @param ddof - Delta degrees of freedom (default 0, the population variance; 1 for the sample variance).
 * @returns The variance.
 * @example
 * ```ts
 * import { varianceOf } from 'omai-engine/base'
 * varianceOf([1, 2, 3, 4], 1) // => 1.6666666666666667
 * ```
 */
export function varianceOf(xs: ArrayLike<number>, ddof = 0): number {
  const n = xs.length
  if (n <= ddof) return Number.NaN
  const m = meanOf(xs)
  const d = new Float64Array(n)
  for (let i = 0; i < n; i++) d[i] = ((xs[i] ?? 0) - m) ** 2
  return pairwiseSum(d) / (n - ddof)
}

/**
 * The number of set bits of a non-negative 32-bit integer (the size of a subset given as a bitmask).
 *
 * @param mask - The bitmask.
 * @returns How many bits are 1.
 * @example
 * ```ts
 * import { popcount } from 'omai-engine/base'
 * popcount(0b1011) // => 3
 * popcount(0) // => 0
 * ```
 */
export function popcount(mask: number): number {
  let c = 0
  let x = mask
  while (x !== 0) {
    x &= x - 1
    c += 1
  }
  return c
}
