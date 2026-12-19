/**
 * Similarity and representation of time series: dynamic time warping (DTW, the cheapest alignment of two series that
 * may run at different speeds, as dtw-python) with its LB_Kim and LB_Keogh lower bounds, piecewise aggregate
 * approximation and the symbolic SAX representation with its MINDIST bound, and the lag of maximum cross-correlation.
 */

import { type Json, minOf, OmaiError } from '../base/index.ts'
import { type ConvolutionMethod, correlate, correlationLags } from '../numerics/convolution/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { primalOf, type TensorLike, toFlat, toVector } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  numbersFromJson,
  numbersToJson,
  type RealSteps,
  runAlgorithm,
  scalar,
  stepChannels,
  type TensorSteps,
  tensor,
  withContract,
} from '../trace/index.ts'
import { float, samples } from './_shared.ts'

// Similarity of time series: dynamic time warping with dtw-python's step patterns, windows and path, its lower
// bounds (LB_Kim, LB_Keogh), piecewise aggregate approximation and SAX symbols, and the lag of maximum
// cross-correlation.

/** A DTW step pattern (dtw-python's names). */
export type StepPattern = 'symmetric1' | 'symmetric2' | 'asymmetric'

/** Options for {@link dtw}. */
export interface DtwOptions {
  /** Step pattern (default 'symmetric2'). */
  readonly stepPattern?: StepPattern
  /** Sakoe-Chiba band: only cells with |i - j| <= window (default none). */
  readonly window?: number
  /**
   * The local cost of matching two samples: `'euclidean'` (default, as dtw-python) or `'squared'`, the squared
   * Euclidean distance, accumulated and reported as the square root of the total (tslearn's `dtw` and the UCR suite,
   * with `stepPattern: 'symmetric1'`).
   */
  readonly cost?: 'euclidean' | 'squared'
}

/** A warping: the cumulative distance, its normalised value and the alignment path. */
export interface DtwResult {
  /** The cumulative cost of the path; with the squared cost, its square root. */
  readonly distance: number
  /**
   * The cumulative cost / (n + m) for symmetric2, / n for asymmetric, NaN for symmetric1 (as dtw-python); with the
   * squared cost, the square root of that.
   */
  readonly normalizedDistance: number
  /** Matched indices into the first and second series, from (0, 0) to (n - 1, m - 1). */
  readonly index1: number[]
  readonly index2: number[]
}

/** A series as flat samples: `n` rows of `d` values. */
interface Rows {
  readonly data: Float64Array
  readonly n: number
  readonly d: number
}

function rows(x: TensorLike): Rows {
  const v = float(x)
  if (v.shape.length === 1) return { data: Float64Array.from(primalOf(v).data), n: v.shape[0] ?? 0, d: 1 }
  if (v.shape.length !== 2) throw new OmaiError('shape', 'dtw: series are [n] or [n, d]')
  return { data: Float64Array.from(primalOf(v).data), n: v.shape[0] ?? 0, d: v.shape[1] ?? 0 }
}

/**
 * Fills one row of a DTW cost table: `prev` holds the row above (from `prevAt`), `cur` receives the row (from `curAt`) with
 * the step that reached each cell in `dir` (from `dirAt`). The stepped algorithm passes its whole matrices (the same array
 * twice), {@link dtwDistance} two rows it swaps. Only the columns inside the band are visited.
 */
type RowFiller = (
  i: number,
  prev: Float64Array,
  prevAt: number,
  cur: Float64Array,
  curAt: number,
  dir: Int8Array,
  dirAt: number,
) => void

/**
 * The row filler of a pair of series: a cell takes the cheapest of the pattern's steps (three costs held in locals, the first
 * of equal costs winning, as dtw-python) plus its local cost, which is computed for the row's band in one pass.
 */
function rowFiller(a: Rows, b: Rows, pattern: StepPattern, window: number, squared: boolean): RowFiller {
  const m = b.n
  const dim = a.d
  const ad = a.data
  const bd = b.data
  // |i - j| is an integer, so the band is the same with the window rounded down (NaN: no band).
  const reach = Number.isNaN(window) ? Number.POSITIVE_INFINITY : Math.floor(window)
  const local = new Float64Array(m)
  return (i, prev, prevAt, cur, curAt, dir, dirAt) => {
    const lo = Math.max(0, i - reach)
    const hi = Math.min(m - 1, i + reach)
    if (lo > hi) return
    if (dim === 1) {
      const x0 = ad[i] ?? 0
      for (let j = lo; j <= hi; j++) {
        const t = x0 - (bd[j] ?? 0)
        local[j] = squared ? t * t : Math.sqrt(t * t)
      }
    } else {
      for (let j = lo; j <= hi; j++) {
        let sum = 0
        for (let k = 0; k < dim; k++) {
          const t = (ad[i * dim + k] ?? 0) - (bd[j * dim + k] ?? 0)
          sum += t * t
        }
        local[j] = squared ? sum : Math.sqrt(sum)
      }
    }
    const inf = Number.POSITIVE_INFINITY
    const above = i > 0
    // The neighbours of the first cell, then carried along the row: the cell to the left, and the two above-left.
    let left = lo > 0 ? (cur[curAt + lo - 1] ?? inf) : inf
    let upLeft = above && lo > 0 ? (prev[prevAt + lo - 1] ?? inf) : inf
    let upLeft2 = above && lo > 1 ? (prev[prevAt + lo - 2] ?? inf) : inf
    let j = lo
    if (i === 0 && lo === 0) {
      // The corner starts the path: its cost is the local cost, with no step into it.
      left = local[0] ?? 0
      cur[curAt] = left
      j = 1
    }
    if (pattern === 'asymmetric') {
      for (; j <= hi; j++) {
        const d = local[j] ?? 0
        const up = above ? (prev[prevAt + j] ?? inf) : inf
        let best = inf
        let choice = -1
        const c0 = up + d
        if (c0 < best) {
          best = c0
          choice = 2
        }
        const c1 = upLeft + d
        if (c1 < best) {
          best = c1
          choice = 0
        }
        const c2 = upLeft2 + d
        if (c2 < best) {
          best = c2
          choice = 3
        }
        cur[curAt + j] = best
        dir[dirAt + j] = choice
        upLeft2 = upLeft
        upLeft = up
      }
    } else {
      const diagonal = pattern === 'symmetric2' ? 2 : 1
      for (; j <= hi; j++) {
        const d = local[j] ?? 0
        const up = above ? (prev[prevAt + j] ?? inf) : inf
        let best = inf
        let choice = -1
        const c0 = upLeft + diagonal * d
        if (c0 < best) {
          best = c0
          choice = 0
        }
        const c1 = left + d
        if (c1 < best) {
          best = c1
          choice = 1
        }
        const c2 = up + d
        if (c2 < best) {
          best = c2
          choice = 2
        }
        cur[curAt + j] = best
        dir[dirAt + j] = choice
        left = best
        upLeft = up
      }
    }
  }
}

/** The paths {@link dtwAlgorithm} logs. */
export type DtwPath = 'dtw/row' | 'dtw/cost' | 'dtw/path'

/** What the DTW table fill logs: the accumulated costs of the row, the cheapest of them, and the warping path at the end. */
export const dtwContract: Contract<unknown, DtwPath> = defineContract({
  'dtw/row': tensor({
    role: 'state',
    shape: ['m'],
    description: 'the accumulated cost of the row just filled (Infinity outside the window)',
  }),
  'dtw/cost': scalar({ description: 'the cheapest accumulated cost in the row', direction: 'lower' }),
  'dtw/path': tensor({
    role: 'output',
    shape: ['pairs'],
    description: 'the warping path as flat (i, j) pairs, at the last row',
  }),
})

/**
 * The state of {@link dtwAlgorithm}: the accumulated-cost matrix g (n by m, row-major, Infinity where unreachable), the
 * step taken to reach each cell, and the next row to fill. Steps fill the next row in place; keep a copy of a state you
 * want to look at later.
 */
export interface DtwState {
  readonly n: number
  readonly m: number
  readonly pattern: StepPattern
  /** The local cost (the accumulated costs of `'squared'` are sums of squares). */
  readonly cost: 'euclidean' | 'squared'
  /** The accumulated costs, row-major `n * m`. */
  readonly g: Float64Array
  /** The step into each cell: 0 diagonal, 1 along the second series, 2 along the first, 3 the (1, 2) step, -1 none. */
  readonly dir: Int8Array
  /** The next row of the first series to fill. */
  row: number
}

/** What {@link dtwAlgorithm} writes. */
export interface DtwChannels {
  readonly 'dtw/cost': RealSteps
  readonly 'dtw/row': TensorSteps<'float64'>
  readonly 'dtw/path': TensorSteps<'float64'>
}

/**
 * The channels of {@link dtwAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { dtwChannels } from 'omai-engine/signal'
 * Object.keys(dtwChannels) // => ['dtw/cost', 'dtw/row', 'dtw/path']
 * ```
 */
export const dtwChannels: ChannelTable<DtwChannels> = {
  'dtw/cost': stepChannels.real(dtwContract['dtw/cost'].description, 'lower'),
  'dtw/row': stepChannels.float64(dtwContract['dtw/row'].description, 'm'),
  'dtw/path': stepChannels.float64(dtwContract['dtw/path'].description, 'pairs'),
}

/**
 * Dynamic time warping as a stepped algorithm, one row of the cost matrix per step: each cell takes the cheapest of
 * the pattern's steps from already-filled cells plus its local cost (the Euclidean distance, or its square with
 * `cost: 'squared'`; the diagonal doubled for symmetric2), within the Sakoe-Chiba band if given. It logs the row, its cheapest cost and, at the last row, the warping
 * path. It is done (`converged`) when every row is filled, `failed` if the corner is unreachable. The state
 * serialises; read the alignment with {@link dtwAlignment}.
 *
 * @param x - First series `[n]` or `[n, d]`.
 * @param y - Second series `[m]` or `[m, d]`.
 * @param options - Step pattern and window.
 * @returns The algorithm.
 * @throws OmaiError with code `shape` for series of different dimension.
 * @concept dynamic-time-warping
 * @index algorithm Dynamic time warping table.
 * @example
 * ```ts
 * import { dtwAlgorithm } from 'omai-engine/signal'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const run = runAlgorithm(dtwAlgorithm([0, 1, 2], [0, 1, 1, 2]), { maxSteps: 10 })
 * [run.status, run.steps, run.state.g[11]] // => ['completed', 3, 0]
 * ```
 */
export function dtwAlgorithm(x: TensorLike, y: TensorLike, options: DtwOptions = {}): Algorithm<DtwState, DtwPath> {
  const a = rows(x)
  const b = rows(y)
  if (a.d !== b.d) throw new OmaiError('shape', 'dtw: series must have the same dimension')
  const n = a.n
  const m = b.n
  const pattern = options.stepPattern ?? 'symmetric2'
  const w = options.window ?? Number.POSITIVE_INFINITY
  const cost = options.cost ?? 'euclidean'
  const fill = rowFiller(a, b, pattern, w, cost === 'squared')
  return {
    name: 'signal/dtw',
    config: { n, m, stepPattern: pattern, window: Number.isFinite(w) ? w : null, cost },
    schema: withContract(channels({}), dtwContract),
    init: () => ({
      n,
      m,
      pattern,
      cost,
      g: new Float64Array(n * m).fill(Number.POSITIVE_INFINITY),
      dir: new Int8Array(n * m).fill(-1),
      row: 0,
    }),
    step: (s, ctx) => {
      const { g, dir } = s
      const i = s.row
      fill(i, g, (i - 1) * m, g, i * m, dir, i * m)
      s.row = i + 1
      const row = g.subarray(i * m, (i + 1) * m)
      if (ctx.wants('dtw/row')) ctx.log('dtw/row', row.slice())
      ctx.log('dtw/cost', minOf(row))
      if (s.row === n && Number.isFinite(g[n * m - 1] ?? Number.NaN)) {
        const path = dtwAlignment(s)
        ctx.log(
          'dtw/path',
          path.index1.flatMap((p, k) => [p, path.index2[k] ?? 0]),
        )
      }
      return s
    },
    done: (s) => (s.row < n ? undefined : Number.isFinite(s.g[n * m - 1] ?? Number.NaN) ? 'completed' : 'failed'),
    reason: (_s, _t, status) =>
      status === 'failed'
        ? 'no alignment has a finite cost under the window and step pattern'
        : `all ${n} rows of the table filled`,
    serialise: (s) => ({
      n: s.n,
      m: s.m,
      pattern: s.pattern,
      cost: s.cost,
      g: numbersToJson(s.g),
      dir: Array.from(s.dir),
      row: s.row,
    }),
    deserialise: (j) => {
      const o = j as unknown as Record<string, Json>
      return {
        n: o['n'] as number,
        m: o['m'] as number,
        pattern: o['pattern'] as StepPattern,
        cost: o['cost'] === 'squared' ? 'squared' : 'euclidean',
        g: Float64Array.from(numbersFromJson(o['g'])),
        dir: Int8Array.from(o['dir'] as number[]),
        row: o['row'] as number,
      }
    },
  }
}

/**
 * The alignment a filled DTW state holds: the cumulative distance, the normalised distance and the warping path traced
 * back from the corner.
 *
 * @param state - A finished state of {@link dtwAlgorithm}.
 * @returns The distance, normalised distance and path.
 * @throws OmaiError with code `value` when no alignment satisfies the window or pattern.
 * @concept dynamic-time-warping
 * @example
 * ```ts
 * import { dtwAlgorithm, dtwAlignment } from 'omai-engine/signal'
 * import { runAlgorithm } from 'omai-engine/trace'
 * dtwAlignment(runAlgorithm(dtwAlgorithm([0, 1], [0, 1]), { maxSteps: 5 }).state).index1 // => [0, 1]
 * ```
 */
export function dtwAlignment(state: DtwState): DtwResult {
  const { n, m, pattern, g, dir } = state
  const total = n === 0 || m === 0 ? Number.POSITIVE_INFINITY : (g[n * m - 1] ?? Number.POSITIVE_INFINITY)
  if (!Number.isFinite(total)) throw new OmaiError('value', 'dtw: no alignment satisfies the window and step pattern')
  const index1: number[] = []
  const index2: number[] = []
  let i = n - 1
  let j = m - 1
  while (true) {
    index1.push(i)
    index2.push(j)
    if (i === 0 && j === 0) break
    const s = dir[i * m + j]
    if (s === 0) {
      i--
      j--
    } else if (s === 1) j--
    else if (s === 2) i--
    else if (s === 3) {
      i--
      j -= 2
      // The asymmetric (1, 2) step skips the intermediate cell of the second series.
    } else throw new OmaiError('value', 'dtw: broken path')
  }
  index1.reverse()
  index2.reverse()
  const normalised = pattern === 'symmetric2' ? total / (n + m) : pattern === 'asymmetric' ? total / n : Number.NaN
  const root = state.cost === 'squared'
  return {
    distance: root ? Math.sqrt(total) : total,
    normalizedDistance: root ? Math.sqrt(normalised) : normalised,
    index1,
    index2,
  }
}

/**
 * Dynamic time warping (dtw-python's dtw): the alignment of two series minimising the cumulative Euclidean distance
 * under a step pattern (symmetric2 weights diagonal steps 2, symmetric1 counts every cell once, asymmetric steps
 * through the first series), optionally within a Sakoe-Chiba band, with the warping path. Ties go to the first step
 * of the pattern, as dtw-python. With `cost: 'squared'` and `stepPattern: 'symmetric1'` it is tslearn's `dtw` (the
 * square root of the cheapest sum of squared differences). {@link dtwAlgorithm} run to the end.
 *
 * @param x - First series `[n]` or `[n, d]`.
 * @param y - Second series `[m]` or `[m, d]`.
 * @param options - Step pattern and window.
 * @returns The distance, normalised distance and path.
 * @throws OmaiError with code `value` when no alignment satisfies the window or pattern.
 * @concept dynamic-time-warping
 * @index function Dynamic time warping.
 * @example
 * ```ts
 * import { dtw } from 'omai-engine/signal'
 * dtw([0, 1, 2], [0, 1, 1, 2]).distance // => 0
 * dtw([0, 1, 2], [0, 2], { cost: 'squared', stepPattern: 'symmetric1' }).distance // => 1
 * ```
 */
export function dtw(x: TensorLike, y: TensorLike, options: DtwOptions = {}): DtwResult {
  return dtwAlignment(runAlgorithm(dtwAlgorithm(x, y, options), { maxSteps: Number.MAX_SAFE_INTEGER }).state)
}

/**
 * The DTW distance alone, with the same steps, band and ties as {@link dtw} but two rows of the cost table instead of the
 * whole table and no warping path: O(m) memory, the figure to use when many pairs are compared (nearest-neighbour
 * classification, clustering). Equal to `dtw(x, y, options).distance` to the last bit.
 *
 * @param x - First series `[n]` or `[n, d]`.
 * @param y - Second series `[m]` or `[m, d]`.
 * @param options - Step pattern, window and local cost.
 * @returns The cumulative distance (with the squared cost, its square root).
 * @throws OmaiError with code `shape` for series of different dimension, `value` when no alignment satisfies the window or pattern.
 * @concept dynamic-time-warping
 * @index function The DTW distance alone.
 * @example
 * ```ts
 * import { dtwDistance } from 'omai-engine/signal'
 * dtwDistance([0, 1, 2], [0, 1, 1, 2]) // => 0
 * dtwDistance([0, 1, 2], [0, 2], { cost: 'squared', stepPattern: 'symmetric1' }) // => 1
 * ```
 */
export function dtwDistance(x: TensorLike, y: TensorLike, options: DtwOptions = {}): number {
  const a = rows(x)
  const b = rows(y)
  if (a.d !== b.d) throw new OmaiError('shape', 'dtw: series must have the same dimension')
  const n = a.n
  const m = b.n
  const squared = options.cost === 'squared'
  const fill = rowFiller(a, b, options.stepPattern ?? 'symmetric2', options.window ?? Number.POSITIVE_INFINITY, squared)
  let prev = new Float64Array(m)
  let cur = new Float64Array(m)
  // The steps are written for every row and read by no one: the path is not asked for.
  const dir = new Int8Array(m)
  for (let i = 0; i < n; i++) {
    cur.fill(Number.POSITIVE_INFINITY)
    fill(i, prev, 0, cur, 0, dir, 0)
    const done = cur
    cur = prev
    prev = done
  }
  const total = n === 0 || m === 0 ? Number.POSITIVE_INFINITY : (prev[m - 1] ?? Number.POSITIVE_INFINITY)
  if (!Number.isFinite(total)) throw new OmaiError('value', 'dtw: no alignment satisfies the window and step pattern')
  return squared ? Math.sqrt(total) : total
}

/**
 * The LB_Kim lower bound of the DTW distance (with symmetric1 steps and absolute differences, the simplified
 * four-feature version): the largest of the differences of first, last, maximum and minimum values.
 *
 * @param q - Query.
 * @param c - Candidate.
 * @returns The bound.
 * @concept dynamic-time-warping
 * @example
 * ```ts
 * import { lbKim } from 'omai-engine/signal'
 * lbKim([0, 2, 1], [1, 3, 1]) // => 1
 * ```
 */
export function lbKim(q: TensorLike, c: TensorLike): number {
  const a = samples(q, 'lbKim')
  const b = samples(c, 'lbKim')
  let amax = Number.NEGATIVE_INFINITY
  let amin = Number.POSITIVE_INFINITY
  let bmax = Number.NEGATIVE_INFINITY
  let bmin = Number.POSITIVE_INFINITY
  for (const v of a) {
    amax = Math.max(amax, v)
    amin = Math.min(amin, v)
  }
  for (const v of b) {
    bmax = Math.max(bmax, v)
    bmin = Math.min(bmin, v)
  }
  return Math.max(
    Math.abs((a[0] ?? 0) - (b[0] ?? 0)),
    Math.abs((a[a.length - 1] ?? 0) - (b[b.length - 1] ?? 0)),
    Math.abs(amax - bmax),
    Math.abs(amin - bmin),
  )
}

/**
 * The LB_Keogh lower bound of the windowed DTW distance (Keogh 2002): the Euclidean distance from the query to the
 * envelope [L, U] of the candidate over a band of radius r (series of equal length).
 *
 * @param q - Query.
 * @param c - Candidate (same length).
 * @param r - Band radius.
 * @returns sqrt(sum of squared excursions outside the envelope).
 * @concept dynamic-time-warping
 * @example
 * ```ts
 * import { lbKeogh } from 'omai-engine/signal'
 * lbKeogh([0, 5, 0], [0, 1, 0], 1) // => 4
 * ```
 */
export function lbKeogh(q: TensorLike, c: TensorLike, r: number): number {
  const a = samples(q, 'lbKeogh')
  const b = samples(c, 'lbKeogh')
  if (a.length !== b.length) throw new OmaiError('shape', 'lbKeogh: series must have the same length')
  let s = 0
  for (let i = 0; i < a.length; i++) {
    let lo = Number.POSITIVE_INFINITY
    let hi = Number.NEGATIVE_INFINITY
    for (let j = Math.max(0, i - r); j <= Math.min(b.length - 1, i + r); j++) {
      lo = Math.min(lo, b[j] ?? 0)
      hi = Math.max(hi, b[j] ?? 0)
    }
    const v = a[i] ?? 0
    if (v > hi) s += (v - hi) ** 2
    else if (v < lo) s += (v - lo) ** 2
  }
  return Math.sqrt(s)
}

/**
 * Piecewise aggregate approximation: the means of w equal-length segments (fractional samples split between
 * neighbouring segments when w does not divide n).
 *
 * @param x - Series.
 * @param w - Number of segments.
 * @returns The segment means `[w]`.
 * @concept symbolic-representation
 * @example
 * ```ts
 * import { paa } from 'omai-engine/signal'
 * paa([1, 2, 3, 4, 5, 6], 3) // => [1.5, 3.5, 5.5]
 * ```
 */
export function paa(x: TensorLike, w: number): number[] {
  const s = samples(x, 'paa')
  const n = s.length
  if (!Number.isInteger(w) || w < 1 || w > n) throw new OmaiError('value', 'paa: 1 <= w <= n')
  const out = new Array<number>(w).fill(0)
  // Sample i covers [i, i + 1) in units of 1 / n of the series; segment k covers [k n / w, (k + 1) n / w).
  for (let k = 0; k < w; k++) {
    const lo = (k * n) / w
    const hi = ((k + 1) * n) / w
    let acc = 0
    for (let i = Math.floor(lo); i < Math.ceil(hi); i++) {
      const overlap = Math.min(hi, i + 1) - Math.max(lo, i)
      if (overlap > 0) acc += overlap * (s[i] ?? 0)
    }
    out[k] = acc / (hi - lo)
  }
  return out
}

/** A symbolic aggregate approximation: the symbol indices and the word. */
export interface SaxResult {
  readonly symbols: number[]
  readonly word: string
  /** The breakpoints of the alphabet (standard normal quantiles). */
  readonly breakpoints: number[]
}

/**
 * Symbolic aggregate approximation (Lin et al. 2003): z-normalise, take the PAA, and map each mean to one of `a`
 * symbols with equiprobable standard-normal breakpoints.
 *
 * @param x - Series.
 * @param w - Word length.
 * @param a - Alphabet size (2 to 26).
 * @returns Symbols, the word (letters from 'a') and the breakpoints.
 * @concept symbolic-representation
 * @index function Symbolic aggregate approximation.
 * @example
 * ```ts
 * import { sax } from 'omai-engine/signal'
 * sax([1, 2, 3, 4, 5, 6, 7, 8], 4, 3).word // => 'aacc'
 * ```
 */
export function sax(x: TensorLike, w: number, a: number): SaxResult {
  if (!Number.isInteger(a) || a < 2 || a > 26) throw new OmaiError('value', 'sax: the alphabet has 2 to 26 symbols')
  const s = samples(x, 'sax')
  let m = 0
  for (const v of s) m += v / s.length
  let sd = 0
  for (const v of s) sd += (v - m) ** 2
  sd = Math.sqrt(sd / s.length)
  const z = Float64Array.from(s, (v) => (sd > 0 ? (v - m) / sd : 0))
  const means = paa(z, w)
  const breakpoints = toFlat(ndtri(Array.from({ length: a - 1 }, (_, k) => (k + 1) / a)))
  const symbols = means.map((v) => breakpoints.filter((b) => v >= b).length)
  return { symbols, word: symbols.map((k) => String.fromCharCode(97 + k)).join(''), breakpoints }
}

/**
 * The MINDIST lower bound between two SAX words of series of length n (Lin et al.): sqrt(n / w) times the Euclidean
 * norm of the cell distances (zero for adjacent symbols, otherwise the gap between breakpoints).
 *
 * @param s1 - First word's symbols.
 * @param s2 - Second word's symbols.
 * @param breakpoints - The alphabet's breakpoints.
 * @param n - Length of the original series.
 * @returns The bound.
 * @concept symbolic-representation
 * @example
 * ```ts
 * import { sax, saxMindist } from 'omai-engine/signal'
 * const a = sax([1, 2, 3, 4, 5, 6, 7, 8], 4, 3)
 * saxMindist(a.symbols, a.symbols, a.breakpoints, 8) // => 0
 * ```
 */
export function saxMindist(s1: TensorLike, s2: TensorLike, breakpoints: TensorLike, n: number): number {
  const breakpointsFlat = toVector(breakpoints, 'saxMindist')
  const s2Flat = toVector(s2, 'saxMindist')
  const s1Flat = toVector(s1, 'saxMindist')
  if (s1Flat.length !== s2Flat.length) throw new OmaiError('shape', 'saxMindist: words must have the same length')
  let s = 0
  for (const [i, r] of s1Flat.entries()) {
    const c = s2Flat[i] ?? 0
    if (Math.abs(r - c) <= 1) continue
    const hi = Math.max(r, c)
    const lo = Math.min(r, c)
    s += ((breakpointsFlat[hi - 1] ?? 0) - (breakpointsFlat[lo] ?? 0)) ** 2
  }
  return Math.sqrt(n / s1Flat.length) * Math.sqrt(s)
}

/**
 * The lag that maximises the cross-correlation sum_n x[n + k] y[n] (so a positive lag means x is delayed relative to
 * y), with scipy.signal.correlation_lags.
 *
 * @param x - First signal.
 * @param y - Second signal.
 * @param method - How the correlation is computed: auto (default; the FFT above the size where it is cheaper, which can
 *   break an exact tie between two lags the other way), direct or fft.
 * @returns The lag in samples.
 * @concept cross-correlation
 * @example
 * ```ts
 * import { crossCorrelationLag } from 'omai-engine/signal'
 * crossCorrelationLag([0, 0, 1, 2, 1, 0], [1, 2, 1, 0, 0, 0]) // => 2
 * ```
 */
export function crossCorrelationLag(x: TensorLike, y: TensorLike, method: ConvolutionMethod = 'auto'): number {
  const a = samples(x, 'crossCorrelationLag')
  const b = samples(y, 'crossCorrelationLag')
  const c = toFlat(correlate(a, b, 'full', method))
  const lags = correlationLags(a.length, b.length, 'full')
  let best = 0
  for (let i = 1; i < c.length; i++) if ((c[i] ?? 0) > (c[best] ?? 0)) best = i
  return lags[best] ?? 0
}
