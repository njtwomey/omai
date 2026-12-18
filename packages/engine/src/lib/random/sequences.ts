/**
 * Quasi-random and space-filling point sets: Sobol' sequences (unscrambled, and Matousek-scrambled with a digital
 * shift, matching `scipy.stats.qmc.Sobol`), Halton sequences (plain, and scrambled by random digit permutations as
 * `scipy.stats.qmc.Halton(scramble=True)`), Latin hypercube samples as in scipy's `LatinHypercube`, Poisson disk
 * (blue-noise) samples by Bridson's algorithm in any dimension, and the exact star discrepancy of a small design.
 *
 * @index function Sobol, Halton and Latin hypercube quasi-random point sets.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  asTensor,
  concat,
  floor,
  fromStorage,
  item,
  max,
  sliceAxis,
  sort,
  sub,
  type Tensor,
  type TensorLike,
  toFlat,
} from '../tensor/index.ts'
import { checkSobol, directions, drawSobol, scrambleDirections } from './_sobol.ts'
import { normalFrom, unitDoubles } from './_unit.ts'
import { uniform, uniformStream } from './continuous.ts'
import { foldIn, type Key, randomBits } from './key.ts'
import { permutation } from './permutation.ts'

/** Options of {@link sobol} and {@link scrambledSobol}. */
export interface SobolOptions {
  /** Index of the first point (default 0); `skip: m` is scipy's `fast_forward(m)`. */
  readonly skip?: number
  /** Bits of precision, 1 to 32 (default 30, as scipy); at most `2^bits` points exist. */
  readonly bits?: number
}

/**
 * Points of the unscrambled Sobol' sequence (Joe and Kuo's new-joe-kuo-6.21201 direction numbers, Gray-code order),
 * the same numbers as `scipy.stats.qmc.Sobol(d, scramble=False).random(n)`, starting at the origin. The first `2^m`
 * points of any two-dimensional projection onto the first dimensions form a (t, m, 2)-net, so take `n` a power of two.
 *
 * @param n - Number of points.
 * @param d - Dimension, 1 to 1111 (the dimensions embedded from the Joe-Kuo table).
 * @param options - `skip` (first index, scipy's `fast_forward`) and `bits` (default 30).
 * @returns A float64 tensor `[n, d]` in `[0, 1)`.
 * @throws OmaiError with code `value` for an unsupported dimension or bit count, or more than `2^bits` points.
 * @concept quasi-random
 * @see https://web.maths.unsw.edu.au/~fkuo/sobol/
 * @index function Sobol' low-discrepancy points.
 * @example
 * ```ts
 * import { sobol } from 'omai-engine/random'
 * Array.from(sobol(4, 2).data) // => [0, 0, 0.5, 0.5, 0.75, 0.25, 0.25, 0.75]
 * Array.from(sobol(2, 2, { skip: 3 }).data) // => [0.25, 0.75, 0.375, 0.375]
 * ```
 */
export function sobol(n: number, d: number, options: SobolOptions = {}): Tensor<'float64'> {
  const skip = options.skip ?? 0
  const bits = options.bits ?? 30
  checkSobol('sobol', n, d, skip, bits)
  const v = Array.from({ length: d }, (_, j) => directions(j, bits))
  return fromStorage(drawSobol(v, new Uint32Array(d), n, skip, bits), [n, d], 'float64')
}

/**
 * Points of a randomised Sobol' sequence: Matousek's linear matrix scramble with a digital shift (scipy's LMS+shift,
 * the default `scipy.stats.qmc.Sobol(d)`), keyed. Each dimension is scrambled from `foldIn(key, dimension)`, so the
 * first columns do not depend on `d`. The scramble keeps the net structure (every dyadic elementary interval of the
 * first `2^m` points holds its share), the points are uniform on the cube marginally, and averages over them are
 * unbiased with the low variance of quasi-Monte Carlo. The numbers differ from scipy's, whose random generator differs.
 *
 * @param k - The random key.
 * @param n - Number of points.
 * @param d - Dimension, 1 to 1111.
 * @param options - `skip` (first index) and `bits` (default 30).
 * @returns A float64 tensor `[n, d]` in `[0, 1)`.
 * @throws OmaiError with code `value` for an unsupported dimension or bit count, or more than `2^bits` points.
 * @concept quasi-random
 * @reference Matousek (1998), On the L2-discrepancy for anchored boxes; Owen (2003), Variance with alternative
 * scramblings of digital nets.
 * @example
 * ```ts
 * import { key, scrambledSobol } from 'omai-engine/random'
 * const x = scrambledSobol(key(0), 8, 1)
 * Array.from(x.data, (u) => Math.floor(u * 8)).sort() // => [0, 1, 2, 3, 4, 5, 6, 7]
 * ```
 */
export function scrambledSobol(k: Key, n: number, d: number, options: SobolOptions = {}): Tensor<'float64'> {
  const skip = options.skip ?? 0
  const bits = options.bits ?? 30
  checkSobol('scrambledSobol', n, d, skip, bits)
  const mask = bits >= 32 ? 0xffffffff : 2 ** bits - 1
  const shift = new Uint32Array(d)
  const v = Array.from({ length: d }, (_, j) => {
    const words = randomBits(foldIn(k, j), bits + 1)
    shift[j] = (words[bits] ?? 0) & mask
    return scrambleDirections(directions(j, bits), bits, words)
  })
  return fromStorage(drawSobol(v, shift, n, skip, bits), [n, d], 'float64')
}

function firstPrimes(d: number): number[] {
  const out: number[] = []
  for (let c = 2; out.length < d; c++) {
    let prime = true
    for (const p of out) {
      if (p * p > c) break
      if (c % p === 0) {
        prime = false
        break
      }
    }
    if (prime) out.push(c)
  }
  return out
}

function radicalInverse(i: number, base: number): number {
  // The digit-by-digit sum of scipy's van der Corput sequence, so the rounding matches.
  let f = 1 / base
  let r = 0
  let n = i
  while (n > 0) {
    r += f * (n % base)
    f /= base
    n = Math.floor(n / base)
  }
  return r
}

/**
 * Points of the Halton low-discrepancy sequence: coordinate j of point i is the radical inverse of i in the j-th prime.
 * By default the sequence starts at index 1, skipping the origin (the convention `numerics.quasiMonteCarlo` relies
 * on). `skip: 0` gives exactly `scipy.stats.qmc.Halton(d, scramble=False).random(n)`, which includes the origin, and
 * `skip: m` matches scipy after `fast_forward(m)`.
 *
 * @param n - Number of points.
 * @param d - Dimension.
 * @param options - `skip`: index of the first point (default 1).
 * @returns A float64 tensor `[n, d]` in the unit cube.
 * @throws OmaiError with code `value` for a negative or non-integer `skip`.
 * @concept quasi-random
 * @example
 * ```ts
 * import { halton } from 'omai-engine/random'
 * Array.from(halton(2, 2).data) // => [0.5, 0.333333, 0.25, 0.666667]
 * Array.from(halton(2, 2, { skip: 0 }).data) // => [0, 0, 0.5, 0.333333]
 * ```
 */
export function halton(n: number, d: number, options: { readonly skip?: number } = {}): Tensor<'float64'> {
  const skip = options.skip ?? 1
  if (!Number.isInteger(skip) || skip < 0) {
    throw new OmaiError('value', `halton: skip must be a non-negative integer, got ${skip}`)
  }
  const primes = firstPrimes(d)
  const out = new Float64Array(n * d)
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) out[i * d + j] = radicalInverse(skip + i, primes[j] ?? 2)
  return fromStorage(out, [n, d], 'float64')
}

/**
 * Points of a scrambled Halton sequence (scipy's `qmc.Halton(d, scramble=True)`): every digit of the radical inverse in
 * the j-th prime base b is mapped through its own random permutation of `0..b-1`, for the `ceil(54 / log2 b) - 1` digits
 * a double holds, leading zeros included, so the origin moves too. The scramble keeps the sequence's stratification
 * and breaks the correlation between high dimensions; each point is uniform on the cube. The permutations come from
 * `foldIn(foldIn(k, dimension), digit)`, so the numbers differ from scipy's, whose random generator differs.
 *
 * @param k - The random key.
 * @param n - Number of points.
 * @param d - Dimension.
 * @param options - `skip`: index of the first point (default 0, as scipy).
 * @returns A float64 tensor `[n, d]` in the unit cube.
 * @throws OmaiError with code `value` for a negative or non-integer `skip`.
 * @concept quasi-random
 * @reference Owen (2017), A randomized Halton algorithm in R.
 * @example
 * ```ts
 * import { key, scrambledHalton } from 'omai-engine/random'
 * const x = scrambledHalton(key(0), 4, 1)
 * // Base 2: each of the four points falls in its own quarter of [0, 1).
 * Array.from(x.data, (u) => Math.floor(u * 4)).sort() // => [0, 1, 2, 3]
 * ```
 */
export function scrambledHalton(
  k: Key,
  n: number,
  d: number,
  options: { readonly skip?: number } = {},
): Tensor<'float64'> {
  const skip = options.skip ?? 0
  if (!Number.isInteger(skip) || skip < 0) {
    throw new OmaiError('value', `scrambledHalton: skip must be a non-negative integer, got ${skip}`)
  }
  const primes = firstPrimes(d)
  const out = new Float64Array(n * d)
  for (const [j, base] of primes.entries()) {
    const digits = Math.ceil(54 / Math.log2(base)) - 1
    const perms = Array.from({ length: digits }, (_, t) => permutation(foldIn(foldIn(k, j), t), base).data)
    for (let i = 0; i < n; i++) {
      let q = skip + i
      let scale = 1 / base
      let r = 0
      for (const perm of perms) {
        r += (perm[q % base] ?? 0) * scale
        q = Math.floor(q / base)
        scale /= base
      }
      out[i * d + j] = r
    }
  }
  return fromStorage(out, [n, d], 'float64')
}

/**
 * The exact star discrepancy of a point set in the unit cube, `sup_t |#{x_i in [0, t)} / n - vol([0, t))|` over the
 * anchored boxes, by enumerating the critical boxes whose corners take the points' coordinates (or 1) on each axis,
 * counting each with open and closed upper edges. The cost is `O(n^(d+1))`: meant for the small designs one compares
 * by eye (a few hundred points in two dimensions); it refuses more than 10^8 box checks.
 *
 * @param points - The points `[n, d]` in `[0, 1]^d`.
 * @returns The star discrepancy, in `(0, 1]`.
 * @throws OmaiError with code `value` for points outside the unit cube or a set too large to enumerate.
 * @concept quasi-random
 * @reference Niederreiter (1992), Random Number Generation and Quasi-Monte Carlo Methods, chapter 2.
 * @example
 * ```ts
 * import { starDiscrepancy } from 'omai-engine/random'
 * starDiscrepancy([[0.5, 0.5]]) // => 0.75
 * // In one dimension it is 1 / (2n) + max |x_(i) - (2i - 1) / (2n)|: the midpoints reach the minimum 1 / (2n).
 * starDiscrepancy([[0.125], [0.375], [0.625], [0.875]]) // => 0.125
 * ```
 */
export function starDiscrepancy(points: TensorLike): number {
  const t = asTensor(points)
  const n = t.shape[0] ?? 0
  const d = t.shape.length === 1 ? 1 : (t.shape[1] ?? 0)
  const flat = toFlat(t)
  if (n === 0 || d === 0) throw new OmaiError('value', 'starDiscrepancy: needs at least one point')
  if (flat.some((v) => !(v >= 0 && v <= 1))) throw new OmaiError('value', 'starDiscrepancy: points must lie in [0, 1]')
  // The candidate upper corners on each axis: the coordinates and 1, sorted and distinct.
  const grids = Array.from({ length: d }, (_, j) =>
    [...new Set([...Array.from({ length: n }, (_, i) => flat[i * d + j] ?? 0), 1])].sort((a, b) => a - b),
  )
  const boxes = grids.reduce((p, g) => p * g.length, 1)
  if (boxes * n > 1e8)
    throw new OmaiError('value', `starDiscrepancy: ${boxes} boxes of ${n} points is too many to enumerate`)
  let worst = 0
  const corner = new Array<number>(d).fill(0)
  for (let b = 0; b < boxes; b++) {
    let rest = b
    let volume = 1
    for (let j = 0; j < d; j++) {
      const g = grids[j] as number[]
      corner[j] = g[rest % g.length] ?? 1
      rest = Math.floor(rest / g.length)
      volume *= corner[j] ?? 1
    }
    let open = 0
    let closed = 0
    for (let i = 0; i < n; i++) {
      let inOpen = true
      let inClosed = true
      for (let j = 0; j < d && inClosed; j++) {
        const v = flat[i * d + j] ?? 0
        const c = corner[j] ?? 1
        if (v >= c) inOpen = false
        if (v > c) inClosed = false
      }
      if (inOpen) open++
      if (inClosed) closed++
    }
    worst = Math.max(worst, volume - open / n, closed / n - volume)
  }
  return worst
}

/**
 * A random shift of a point set (Cranley-Patterson): one uniform vector is added to every point, modulo 1, so each point
 * stays in the unit cube and the set keeps its spacing (up to the wrap-around) while its position is random. Averages over
 * shifted copies of a quasi-random set are unbiased, which gives error estimates that the plain set cannot.
 *
 * @param k - The random key (one shift vector).
 * @param points - The points `[n, d]` in the unit cube.
 * @returns The shifted points `[n, d]`.
 * @throws OmaiError with code `shape` unless the points are a matrix.
 * @concept quasi-random
 * @reference Cranley and Patterson (1976), Randomization of number theoretic methods for multiple integration.
 * @index function Random shift of a point set modulo 1 (Cranley-Patterson).
 * @example
 * ```ts
 * import { key, randomShift } from 'omai-engine/random'
 * import { toFlat } from 'omai-engine/tensor'
 * // The gaps between the points of a shifted set are those of the set, wrapped round the unit interval.
 * const x = toFlat(randomShift(key(0), [[0], [0.25], [0.5], [0.75]]))
 * x.every((v) => v >= 0 && v < 1) // => true
 * ```
 */
export function randomShift(k: Key, points: TensorLike): Tensor<'float64'> {
  const t = asTensor(points)
  if (t.shape.length !== 2) throw new OmaiError('shape', 'randomShift: the points must be [n, d]')
  const moved = add(t, uniform(k, [t.shape[1] as number]))
  return sub(moved, floor(moved)) as Tensor<'float64'>
}

/**
 * The largest gap between neighbouring values on the unit interval, counting the ends: the gap from 0 to the smallest value
 * and from the largest to 1 as well as those between the values. It is the dispersion of a one-dimensional point set, the
 * radius of the largest hole; the equispaced midpoints of n values give 1 / n, the minimum.
 *
 * @param values - Values in [0, 1].
 * @returns The largest gap.
 * @throws OmaiError with code `value` for values outside [0, 1] or none at all.
 * @concept quasi-random
 * @index function Largest gap of values on the unit interval, ends included.
 * @example
 * ```ts
 * import { maxGap } from 'omai-engine/random'
 * maxGap([0.125, 0.375, 0.625, 0.875]) // => 0.25
 * maxGap([0.5]) // => 0.5
 * ```
 */
export function maxGap(values: TensorLike): number {
  const v = asTensor(values)
  const flat = toFlat(v)
  if (flat.length === 0) throw new OmaiError('value', 'maxGap: needs at least one value')
  if (flat.some((x) => !(x >= 0 && x <= 1))) throw new OmaiError('value', 'maxGap: values must lie in [0, 1]')
  const edges = concat([asTensor([0]), sort(v), asTensor([1])], 0)
  const n = edges.shape[0] as number
  const gaps = sub(sliceAxis(edges, 0, 1, n), sliceAxis(edges, 0, 0, n - 1))
  return item(max(gaps)) as number
}

/**
 * A Latin hypercube sample: each axis is split into `n` strata and every stratum holds exactly one point, jittered
 * uniformly within it (scipy's `LatinHypercube(d)`) or at its centre with `centered` (scipy's `scramble=False`).
 *
 * @param k - The random key.
 * @param n - Number of points.
 * @param d - Dimension.
 * @param options - `centered`: put each point at the centre of its stratum (default false).
 * @returns A float64 tensor `[n, d]` in the unit cube.
 * @concept quasi-random
 * @index function Latin hypercube sample.
 * @example
 * ```ts
 * import { key, latinHypercube } from 'omai-engine/random'
 * const x = latinHypercube(key(0), 4, 1)
 * Array.from(x.data, (v) => Math.floor(v * 4)).sort() // => [0, 1, 2, 3]
 * Array.from(latinHypercube(key(0), 4, 1, { centered: true }).data).sort() // => [0.125, 0.375, 0.625, 0.875]
 * ```
 */
export function latinHypercube(
  k: Key,
  n: number,
  d: number,
  options: { readonly centered?: boolean } = {},
): Tensor<'float64'> {
  const centered = options.centered ?? false
  const out = new Float64Array(n * d)
  for (let j = 0; j < d; j++) {
    const kj = foldIn(k, j)
    const u = unitDoubles(foldIn(kj, 0), 2 * n)
    // Shuffle the strata with the first n uniforms, jitter within them with the rest.
    const strata = Array.from({ length: n }, (_, i) => i)
    for (let i = n - 1; i > 0; i--) {
      const r = Math.floor((u[i] ?? 0) * (i + 1))
      ;[strata[i], strata[r]] = [strata[r] as number, strata[i] as number]
    }
    for (let i = 0; i < n; i++) out[i * d + j] = ((strata[i] ?? 0) + (centered ? 0.5 : (u[n + i] ?? 0))) / n
  }
  return fromStorage(out, [n, d], 'float64')
}

/** Options of {@link poissonDisk}. */
export interface PoissonDiskOptions {
  /** Maximum number of points (default: keep adding until no candidate fits). */
  readonly n?: number
  /** Candidates tried around an active point before it is retired (default 30). */
  readonly candidates?: number
  /** `'volume'` draws candidates uniformly in the annulus `[r, 2r]` (default); `'surface'` at distance `1.001 r`. */
  readonly hypersphere?: 'volume' | 'surface'
  /** Lower corner of the box (default zeros). */
  readonly lower?: readonly number[]
  /** Upper corner of the box (default ones). */
  readonly upper?: readonly number[]
}

const MAX_CELLS = 2 ** 24

/**
 * A Poisson disk (blue-noise) sample by Bridson's algorithm in any dimension: no two points closer than `radius`, and
 * new points are added next to existing ones until no candidate fits, so the box is covered evenly without the
 * clumps of independent uniforms (scipy's `qmc.PoissonDisk(d, radius=...).fill_space()`). An active point stays
 * active until `candidates` tries in a row fail, as in Bridson's paper (scipy retires it after one round, which
 * leaves a sparser sample). A background grid of cells of side `radius / sqrt(d)` makes each check local.
 *
 * @param k - The random key.
 * @param d - Dimension (small: the grid has `(sqrt(d) / radius)^d` cells).
 * @param radius - Minimum distance between points, in the units of the box.
 * @param options - `n`, `candidates`, `hypersphere`, `lower` and `upper`.
 * @returns A float64 tensor `[m, d]` of points in the closed box.
 * @throws OmaiError with code `value` for invalid arguments or a grid of more than 2^24 cells.
 * @concept quasi-random
 * @reference Bridson (2007), Fast Poisson disk sampling in arbitrary dimensions, SIGGRAPH sketches.
 * @index function Blue-noise (Poisson disk) sample.
 * @example
 * ```ts
 * import { key, poissonDisk } from 'omai-engine/random'
 * const x = poissonDisk(key(0), 2, 0.2)
 * const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = x.data
 * Math.hypot(x0 - x1, y0 - y1) >= 0.2 // => true
 * poissonDisk(key(0), 2, 0.2, { n: 5 }).shape // => [5, 2]
 * ```
 */
export function poissonDisk(k: Key, d: number, radius: number, options: PoissonDiskOptions = {}): Tensor<'float64'> {
  const lower = options.lower ?? new Array<number>(d).fill(0)
  const upper = options.upper ?? new Array<number>(d).fill(1)
  const limit = options.n ?? Infinity
  const candidates = options.candidates ?? 30
  const surface = options.hypersphere === 'surface'
  if (!Number.isInteger(d) || d < 1) throw new OmaiError('value', `poissonDisk: dimension must be positive`)
  if (!(radius > 0) || !Number.isFinite(radius)) throw new OmaiError('value', 'poissonDisk: radius must be > 0')
  if (lower.length !== d || upper.length !== d || lower.some((lo, j) => !((upper[j] ?? 0) > lo))) {
    throw new OmaiError('value', 'poissonDisk: bounds must have length d with upper > lower')
  }
  if (!(limit >= 0) || !Number.isInteger(candidates) || candidates < 1) {
    throw new OmaiError('value', 'poissonDisk: n must be non-negative and candidates a positive integer')
  }
  const cell = radius / Math.sqrt(d)
  const size = lower.map((lo, j) => Math.max(1, Math.ceil(((upper[j] ?? 1) - lo) / cell)))
  const total = size.reduce((a, b) => a * b, 1)
  if (total > MAX_CELLS) {
    throw new OmaiError('value', `poissonDisk: the grid would have ${total} cells; use a larger radius or fewer dims`)
  }
  const stride = new Array<number>(d)
  for (let j = d - 1, s = 1; j >= 0; j--) {
    stride[j] = s
    s *= size[j] ?? 1
  }
  const grid = new Int32Array(total).fill(-1)
  const points: number[] = []
  const reach = Math.ceil(Math.sqrt(d))
  const r2 = radius * radius
  const next = uniformStream(k)
  const index = new Int32Array(d)

  const cellIndex = (x: Float64Array): number => {
    let c = 0
    for (let j = 0; j < d; j++) {
      const i = Math.min((size[j] ?? 1) - 1, Math.floor(((x[j] ?? 0) - (lower[j] ?? 0)) / cell))
      index[j] = i
      c += i * (stride[j] ?? 0)
    }
    return c
  }
  // Depth-first over neighbouring cells, pruning any whose nearest face is already at least the radius away.
  const clash = (x: Float64Array, axis: number, offset: number, gap2: number): boolean => {
    if (axis === d) {
      const p = grid[offset] ?? -1
      if (p < 0) return false
      let s = 0
      for (let j = 0; j < d; j++) s += ((x[j] ?? 0) - (points[p * d + j] ?? 0)) ** 2
      return s < r2
    }
    const i0 = index[axis] ?? 0
    const lo = (lower[axis] ?? 0) + i0 * cell
    const xi = x[axis] ?? 0
    for (let di = -reach; di <= reach; di++) {
      const i = i0 + di
      if (i < 0 || i >= (size[axis] ?? 1)) continue
      const gap = di < 0 ? xi - (lo + (di + 1) * cell) : di > 0 ? lo + di * cell - xi : 0
      const g2 = gap2 + gap * gap
      if (g2 >= r2) continue
      if (clash(x, axis + 1, offset + i * (stride[axis] ?? 0), g2)) return true
    }
    return false
  }
  const add = (x: Float64Array, c: number): void => {
    grid[c] = points.length / d
    for (let j = 0; j < d; j++) points.push(x[j] ?? 0)
  }

  const active: number[] = []
  if (limit >= 1) {
    const first = Float64Array.from(lower, (lo, j) => lo + next() * ((upper[j] ?? 1) - lo))
    add(first, cellIndex(first))
    active.push(0)
  }
  const x = new Float64Array(d)
  while (active.length > 0 && points.length / d < limit) {
    const slot = Math.floor(next() * active.length)
    const centre = active[slot] ?? 0
    let placed = false
    for (let t = 0; t < candidates && !placed; t++) {
      let norm2 = 0
      for (let j = 0; j < d; j++) {
        const z = normalFrom(next)
        x[j] = z
        norm2 += z * z
      }
      const rho = surface ? 1.001 * radius : radius * (1 + next() * (2 ** d - 1)) ** (1 / d)
      const scale = rho / Math.sqrt(norm2)
      let inside = true
      for (let j = 0; j < d; j++) {
        const xj = (points[centre * d + j] ?? 0) + scale * (x[j] ?? 0)
        x[j] = xj
        if (xj < (lower[j] ?? 0) || xj > (upper[j] ?? 1)) inside = false
      }
      if (!inside) continue
      const c = cellIndex(x)
      if ((grid[c] ?? -1) >= 0 || clash(x, 0, 0, 0)) continue
      active.push(points.length / d)
      add(x, c)
      placed = true
    }
    if (!placed) {
      active[slot] = active[active.length - 1] ?? 0
      active.pop()
    }
  }
  return fromStorage(Float64Array.from(points), [points.length / d, d], 'float64')
}
