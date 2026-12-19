/**
 * Stereo correspondence on rectified pairs: block-matching disparity (SAD, SSD or normalised cross-correlation over a
 * window, winner-takes-all with parabolic sub-pixel refinement and a left-right consistency check), Hirschmüller's
 * semi-global matching (pixel costs aggregated along 4 or 8 paths with the P1 and P2 smoothness penalties), and depth
 * and 3-D points from disparity (cv2.reprojectImageTo3D). The window costs are summed by running sums along the rows and
 * columns (a few operations a window whatever its size), or directly, in the window's order, as an option.
 */

// TODO: OpenCV's StereoBM pre-filtering and texture thresholds, and SGBM's Birchfield-Tomasi sampling-insensitive cost.

import { OmaiError } from '../base/index.ts'
import { type Tensor, type TensorLike, toMatrix } from '../tensor/index.ts'
import { greyOf, imageTensor } from './_image.ts'
import { type WindowSums, windowSums, windowSumsBound } from './_window-sums.ts'

export type { WindowSums } from './_window-sums.ts'

/** The window costs of {@link blockMatching}. */
export type MatchCost = 'sad' | 'ssd' | 'ncc'

/** Options of the disparity estimators. */
export interface DisparityOptions {
  /** Disparities searched (default 16) from minDisparity (default 0). */
  readonly numDisparities?: number
  readonly minDisparity?: number
  /** The odd window side (default 5 for block matching, 3 for semi-global matching). */
  readonly blockSize?: number
  /** Check left-right consistency (default true), allowing this difference (default 1). */
  readonly lrCheck?: boolean
  readonly maxDiff?: number
  /**
   * How the SAD and SSD window costs are summed (default 'running'): by running sums along the rows and then the columns of each
   * disparity's absolute or squared differences, so a window costs a few operations whatever its size, or 'direct', adding the
   * window's terms in order. The costs differ in the last bits (a few ulps in practice; the bound the code works with is 2e-11 of the
   * largest term for a window of 5 on an image 1000 pixels across). Block matching keeps the winner of the direct sums at every pixel: a
   * pixel whose lowest cost is not clear of the second lowest by twice the bound takes the direct sums at all its disparities, so ties
   * still go to the lowest disparity, and its sub-pixel offset differs from the direct one by at most 3e-9 (a few ulps in practice).
   * Semi-global matching aggregates the costs along paths, where a near tie of the aggregated costs could go the other way; on the
   * images tried it never did. Normalised cross-correlation, an image with a NaN or a value of 1e150 or more, and a window of less
   * than one pixel are always summed directly.
   */
  readonly windowSums?: WindowSums
}

/**
 * An image extended by `pad` pixels on every side by replicating its border: `(h + 2 pad) x (w + 2 pad)`, row-major. A window
 * that reaches past the border then reads the replicated pixel without clamping its coordinates.
 */
function replicated(img: Float64Array, h: number, w: number, pad: number): Float64Array {
  const ph = h + 2 * pad
  const pw = w + 2 * pad
  const out = new Float64Array(ph * pw)
  for (let y = 0; y < ph; y++) {
    const row = Math.min(h - 1, Math.max(0, y - pad)) * w
    for (let x = 0; x < pw; x++) out[y * pw + x] = img[row + Math.min(w - 1, Math.max(0, x - pad))] ?? 0
  }
  return out
}

/** The images' values the running sums are used for: finite, and so small that no sum of squares can overflow. */
function summable(a: Float64Array): boolean {
  for (let i = 0; i < a.length; i++) if (!(Math.abs(a[i] ?? 0) < 1e150)) return false
  return true
}

/** The SAD or SSD cost of the window centred at left (y, x) against the one at xo, its terms added in order (row by row). */
function directCost(
  A: Float64Array,
  B: Float64Array,
  pw: number,
  pad: number,
  half: number,
  y: number,
  x: number,
  xo: number,
  squared: boolean,
): number {
  let s = 0
  if (!squared) {
    for (let dy = -half; dy <= half; dy++) {
      const ra = (y + dy + pad) * pw + x + pad
      const rb = (y + dy + pad) * pw + xo + pad
      for (let dx = -half; dx <= half; dx++) s += Math.abs((A[ra + dx] ?? 0) - (B[rb + dx] ?? 0))
    }
  } else {
    for (let dy = -half; dy <= half; dy++) {
      const ra = (y + dy + pad) * pw + x + pad
      const rb = (y + dy + pad) * pw + xo + pad
      for (let dx = -half; dx <= half; dx++) s += ((A[ra + dx] ?? 0) - (B[rb + dx] ?? 0)) ** 2
    }
  }
  return s
}

/**
 * The SAD or SSD costs of every window at every disparity by running sums (`windowSums`): the absolute or squared differences of
 * each disparity are summed along the rows and down the columns. Returns the bound on how far a cost can be from the direct sum.
 */
function runningCosts(
  vol: Float64Array,
  A: Float64Array,
  B: Float64Array,
  h: number,
  w: number,
  dmin: number,
  nd: number,
  half: number,
  squared: boolean,
  rightReference: boolean,
): number {
  const pad = Math.max(0, half)
  const win = 2 * half + 1
  const pw = w + 2 * pad
  const ph = h + 2 * pad
  const terms = new Float64Array(ph * pw)
  const scratch = new Float64Array((ph + 1) * w)
  let bound = 0
  for (let k = 0; k < nd; k++) {
    // The disparity's terms compare the first image at padded column v with the second at v + shift; the windows whose second window is
    // inside the image are those of the columns x0 to x1 - 1.
    const d = dmin + k
    const shift = rightReference ? d : -d
    const x0 = Math.max(0, -shift)
    const x1 = Math.min(w, w - shift)
    if (x0 >= x1) continue
    const cols = x1 - x0 + 2 * pad
    let largest = 0
    for (let u = 0; u < ph; u++) {
      const ra = u * pw + x0
      const rb = ra + shift
      const t = u * cols
      for (let j = 0; j < cols; j++) {
        const diff = (A[ra + j] ?? 0) - (B[rb + j] ?? 0)
        const e = squared ? diff * diff : Math.abs(diff)
        terms[t + j] = e
        if (e > largest) largest = e
      }
    }
    windowSums(terms, ph, cols, win, scratch, vol, x0 * nd + k, w * nd, nd)
    bound = Math.max(bound, windowSumsBound(ph, cols, win, largest))
  }
  return bound
}

/** How flat the parabola through the costs of a pixel's best disparity and its neighbours may be, in bounds, before its sub-pixel offset is not taken from the running sums. */
const FLAT_PARABOLA = 2 ** 30

/**
 * Settle the costs of the running sums where their rounding could change a pixel's result. A pixel whose lowest cost is clear of the
 * others by more than twice the bound has the winner of the direct sums; one with a close second (flat or textureless windows, ties)
 * takes the direct sums at every disparity, so the winner and the tie rule (the lowest disparity) are the direct ones. The sub-pixel
 * offset is also read from the direct sums where the parabola through the winner and its neighbours is flatter than `FLAT_PARABOLA`
 * bounds, where the rounding could move it by more than 3 / FLAT_PARABOLA.
 */
function settle(
  vol: Float64Array,
  h: number,
  w: number,
  nd: number,
  bound: number,
  direct: (y: number, x: number, k: number) => number,
): void {
  for (let p = 0; p < h * w; p++) {
    const base = p * nd
    let best = -1
    let lowest = Number.POSITIVE_INFINITY
    let second = Number.POSITIVE_INFINITY
    for (let k = 0; k < nd; k++) {
      const v = vol[base + k] ?? Number.POSITIVE_INFINITY
      if (v < lowest) {
        second = lowest
        lowest = v
        best = k
      } else if (v < second) second = v
    }
    if (best < 0) continue
    // A second cost within twice the bound of the lowest (a tie, or a flat cost) leaves the winner to the direct sums.
    let again = second <= lowest + 2 * bound
    if (!again && best > 0 && best < nd - 1) {
      const a = vol[base + best - 1] ?? 0
      const c = vol[base + best + 1] ?? 0
      again = Number.isFinite(a) && Number.isFinite(c) && a - 2 * lowest + c <= FLAT_PARABOLA * bound
    }
    if (!again) continue
    const y = Math.floor(p / w)
    const x = p - y * w
    for (let k = 0; k < nd; k++)
      if (Number.isFinite(vol[base + k] ?? Number.POSITIVE_INFINITY)) vol[base + k] = direct(y, x, k)
  }
}

/**
 * The cost volume [h][w][d] of matching left (y, x) with right (y, x - d): the cost of each window summed over the window's rows and,
 * in a row, its columns, over copies of the images extended by the window's half width. SAD and SSD costs are summed by running sums
 * unless `running` is false, then settled where the rounding of the running sums could change the winner (see `settle`).
 */
function costVolume(
  L: Float64Array,
  R: Float64Array,
  h: number,
  w: number,
  dmin: number,
  nd: number,
  half: number,
  cost: MatchCost,
  rightReference: boolean,
  running: boolean,
): Float64Array {
  const vol = new Float64Array(h * w * nd).fill(Number.POSITIVE_INFINITY)
  // Reference left: compare left (x) with right (x - d); reference right: right (x) with left (x + d).
  const pad = Math.max(0, half)
  const A = replicated(rightReference ? R : L, h, w, pad)
  const B = replicated(rightReference ? L : R, h, w, pad)
  const pw = w + 2 * pad
  const squared = cost === 'ssd'
  if (running && cost !== 'ncc' && half >= 0 && Number.isInteger(dmin) && summable(A) && summable(B)) {
    const bound = runningCosts(vol, A, B, h, w, dmin, nd, half, squared, rightReference)
    if (bound > 0)
      settle(vol, h, w, nd, bound, (y, x, k) =>
        directCost(A, B, pw, pad, half, y, x, rightReference ? x + dmin + k : x - dmin - k, squared),
      )
    return vol
  }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let k = 0; k < nd; k++) {
        const d = dmin + k
        const xo = rightReference ? x + d : x - d
        if (xo < 0 || xo >= w) continue
        let s = 0
        if (cost !== 'ncc') s = directCost(A, B, pw, pad, half, y, x, xo, squared)
        else {
          let sa = 0
          let sb = 0
          let saa = 0
          let sbb = 0
          let sab = 0
          let n = 0
          for (let dy = -half; dy <= half; dy++) {
            const ra = (y + dy + pad) * pw + x + pad
            const rb = (y + dy + pad) * pw + xo + pad
            for (let dx = -half; dx <= half; dx++) {
              const a = A[ra + dx] ?? 0
              const b = B[rb + dx] ?? 0
              sa += a
              sb += b
              saa += a * a
              sbb += b * b
              sab += a * b
              n++
            }
          }
          const va = saa - (sa * sa) / n
          const vb = sbb - (sb * sb) / n
          const cov = sab - (sa * sb) / n
          s = va > 1e-12 && vb > 1e-12 ? -cov / Math.sqrt(va * vb) : 0
        }
        vol[(y * w + x) * nd + k] = s
      }
  return vol
}

/** Winner-takes-all over a cost volume with parabolic sub-pixel refinement; -1 where nothing was comparable. */
function winners(vol: Float64Array, h: number, w: number, dmin: number, nd: number): Float64Array {
  const out = new Float64Array(h * w).fill(-1)
  for (let p = 0; p < h * w; p++) {
    let best = -1
    let bv = Number.POSITIVE_INFINITY
    for (let k = 0; k < nd; k++) {
      const v = vol[p * nd + k] ?? Number.POSITIVE_INFINITY
      if (v < bv) {
        bv = v
        best = k
      }
    }
    if (best < 0) continue
    let d = dmin + best
    if (best > 0 && best < nd - 1) {
      const a = vol[p * nd + best - 1] ?? 0
      const c = vol[p * nd + best + 1] ?? 0
      const denom = a - 2 * bv + c
      if (Number.isFinite(a) && Number.isFinite(c) && denom > 0) d += (0.5 * (a - c)) / denom
    }
    out[p] = d
  }
  return out
}

function consistency(dl: Float64Array, dr: Float64Array, w: number, maxDiff: number): Float64Array {
  const out = new Float64Array(dl.length)
  for (let p = 0; p < dl.length; p++) {
    const d = dl[p] ?? 0
    const x = p % w
    const xr = Math.round(x - d)
    const e = dr[p - x + xr] ?? -1
    out[p] = d < 0 || xr < 0 || xr >= w ? -1 : e >= 0 && Math.abs(d - e) <= maxDiff ? d : -1
  }
  return out
}

function pairOf(
  left: TensorLike,
  right: TensorLike,
  name: string,
): { L: Float64Array; R: Float64Array; h: number; w: number } {
  const l = greyOf(left, name)
  const r = greyOf(right, name)
  if (l.h !== r.h || l.w !== r.w) throw new OmaiError('shape', `${name}: the images differ in shape`)
  return { L: l.data, R: r.data, h: l.h, w: l.w }
}

/**
 * Disparity by block matching on a rectified pair: for each left pixel, the disparity d in the search range whose
 * window (borders replicated) best matches the right image at x - d by SAD, SSD or normalised cross-correlation, refined
 * to sub-pixel by a parabola through the neighbouring costs; with lrCheck, disparities that disagree with the
 * right-referenced match by more than maxDiff become -1 (invalid).
 *
 * @param left - Left image `[H, W]`.
 * @param right - Right image `[H, W]`.
 * @param options - Search range, window, cost, the consistency check and how the window costs are summed (`windowSums`).
 * @returns The disparity map `[H, W]` (-1 where invalid).
 * @concept stereo-matching
 * @index function Disparity by block matching on a rectified pair.
 * @example
 * ```ts
 * import { blockMatching } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * const tex = (x: number, y: number) => Math.sin(x * 1.3) * Math.cos(y * 0.7) + Math.sin(x * 0.4 + y)
 * const L = Array.from({ length: 12 }, (_, y) => Array.from({ length: 24 }, (_, x) => tex(x, y)))
 * const R = Array.from({ length: 12 }, (_, y) => Array.from({ length: 24 }, (_, x) => tex(x + 3, y)))
 * Math.round((toArray(blockMatching(L, R, { numDisparities: 8 })) as number[][])[6][12]) // => 3
 * ```
 */
export function blockMatching(
  left: TensorLike,
  right: TensorLike,
  options: DisparityOptions & { readonly cost?: MatchCost } = {},
): Tensor {
  const { L, R, h, w } = pairOf(left, right, 'blockMatching')
  const nd = options.numDisparities ?? 16
  const dmin = options.minDisparity ?? 0
  const half = Math.floor((options.blockSize ?? 5) / 2)
  const cost = options.cost ?? 'sad'
  const running = (options.windowSums ?? 'running') === 'running'
  const dl = winners(costVolume(L, R, h, w, dmin, nd, half, cost, false, running), h, w, dmin, nd)
  if (options.lrCheck === false) return imageTensor(dl, h, w)
  const dr = winners(costVolume(L, R, h, w, dmin, nd, half, cost, true, running), h, w, dmin, nd)
  return imageTensor(consistency(dl, dr, w, options.maxDiff ?? 1), h, w)
}

/** Aggregate a cost volume along the given directions (Hirschmüller's recursion), summed over paths. */
function aggregate(
  C: Float64Array,
  h: number,
  w: number,
  nd: number,
  dirs: readonly (readonly [number, number])[],
  P1: number,
  P2: number,
): Float64Array {
  const S = new Float64Array(h * w * nd)
  for (const [dy, dx] of dirs) {
    const Lr = new Float64Array(h * w * nd)
    // Visit pixels so that p - r is always visited before p.
    const ys = dy > 0 ? [...Array(h).keys()] : dy < 0 ? [...Array(h).keys()].reverse() : [...Array(h).keys()]
    const xs = dx > 0 ? [...Array(w).keys()] : dx < 0 ? [...Array(w).keys()].reverse() : [...Array(w).keys()]
    for (const y of ys)
      for (const x of xs) {
        const p = y * w + x
        const py = y - dy
        const px = x - dx
        const inside = py >= 0 && py < h && px >= 0 && px < w
        let prevMin = 0
        if (inside) {
          prevMin = Number.POSITIVE_INFINITY
          for (let k = 0; k < nd; k++) prevMin = Math.min(prevMin, Lr[(py * w + px) * nd + k] ?? 0)
        }
        for (let k = 0; k < nd; k++) {
          const c = C[p * nd + k] ?? 0
          let v = c
          if (inside) {
            const q = (py * w + px) * nd
            const same = Lr[q + k] ?? 0
            const lo = k > 0 ? (Lr[q + k - 1] ?? 0) + P1 : Number.POSITIVE_INFINITY
            const hi = k < nd - 1 ? (Lr[q + k + 1] ?? 0) + P1 : Number.POSITIVE_INFINITY
            v = c + Math.min(same, lo, hi, prevMin + P2) - prevMin
          }
          Lr[p * nd + k] = v
          S[p * nd + k] = (S[p * nd + k] ?? 0) + v
        }
      }
  }
  return S
}

/**
 * Semi-global matching (Hirschmüller 2008): window SAD costs (out-of-range disparities cost the largest observed cost)
 * aggregated along 4 or 8 straight paths with penalty P1 for a disparity change of one and P2 for larger jumps, then
 * winner-takes-all with sub-pixel refinement and an optional left-right check.
 *
 * @param left - Left image `[H, W]`.
 * @param right - Right image `[H, W]`.
 * @param options - Search range, window (default 3), P1 and P2 (defaults 0.1 and 0.4 of a window's worth of unit
 *   cost), paths (4 or 8, default 8), the consistency check and how the window costs are summed (`windowSums`).
 * @returns The disparity map (-1 where invalid).
 * @concept stereo-matching
 * @index function Semi-global matching.
 * @example
 * ```ts
 * import { semiGlobalMatching } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * const tex = (x: number, y: number) => Math.sin(x * 1.3) * Math.cos(y * 0.7) + Math.sin(x * 0.4 + y)
 * const L = Array.from({ length: 10 }, (_, y) => Array.from({ length: 20 }, (_, x) => tex(x, y)))
 * const R = Array.from({ length: 10 }, (_, y) => Array.from({ length: 20 }, (_, x) => tex(x + 2, y)))
 * Math.round((toArray(semiGlobalMatching(L, R, { numDisparities: 6 })) as number[][])[5][10]) // => 2
 * ```
 */
export function semiGlobalMatching(
  left: TensorLike,
  right: TensorLike,
  options: DisparityOptions & { readonly P1?: number; readonly P2?: number; readonly paths?: 4 | 8 } = {},
): Tensor {
  const { L, R, h, w } = pairOf(left, right, 'semiGlobalMatching')
  const nd = options.numDisparities ?? 16
  const dmin = options.minDisparity ?? 0
  const bs = options.blockSize ?? 3
  const half = Math.floor(bs / 2)
  const P1 = options.P1 ?? 0.1 * bs * bs
  const P2 = options.P2 ?? 0.4 * bs * bs
  const running = (options.windowSums ?? 'running') === 'running'
  const dirs: [number, number][] =
    (options.paths ?? 8) === 4
      ? [
          [0, 1],
          [0, -1],
          [1, 0],
          [-1, 0],
        ]
      : [
          [0, 1],
          [0, -1],
          [1, 0],
          [-1, 0],
          [1, 1],
          [1, -1],
          [-1, 1],
          [-1, -1],
        ]
  const solve = (rightReference: boolean): Float64Array => {
    const C = costVolume(L, R, h, w, dmin, nd, half, 'sad', rightReference, running)
    let top = 0
    for (const v of C) if (Number.isFinite(v)) top = Math.max(top, v)
    for (let i = 0; i < C.length; i++) if (!Number.isFinite(C[i] ?? 0)) C[i] = top
    return winners(aggregate(C, h, w, nd, dirs, P1, P2), h, w, dmin, nd)
  }
  const dl = solve(false)
  if (options.lrCheck === false) return imageTensor(dl, h, w)
  return imageTensor(consistency(dl, solve(true), w, options.maxDiff ?? 1), h, w)
}

/**
 * Depth from disparity: Z = focal baseline / d for positive disparities, 0 elsewhere.
 *
 * @param disparity - Disparity `[H, W]`.
 * @param focal - The focal length in pixels.
 * @param baseline - The baseline (in the units of the depth).
 * @returns Depth `[H, W]`.
 * @concept stereo-matching
 * @example
 * ```ts
 * import { disparityToDepth } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(disparityToDepth([[2, 4, -1]], 100, 0.1)) // => [[5, 2.5, 0]]
 * ```
 */
export function disparityToDepth(disparity: TensorLike, focal: number, baseline: number): Tensor {
  const d = greyOf(disparity, 'disparityToDepth')
  const depth = new Float64Array(d.data.length)
  for (let i = 0; i < depth.length; i++) {
    const v = d.data[i] ?? 0
    depth[i] = v > 0 ? (focal * baseline) / v : 0
  }
  return imageTensor(depth, d.h, d.w)
}

/**
 * Reproject a disparity map to 3-D (cv2.reprojectImageTo3D): [X, Y, Z, W] = Q [x, y, d, 1] for every pixel,
 * dehomogenised.
 *
 * @param disparity - Disparity `[H, W]`.
 * @param Q - The 4 x 4 disparity-to-depth matrix (from {@link stereoRectify}).
 * @returns Points `[H, W, 3]`.
 * @concept stereo-matching
 * @example
 * ```ts
 * import { reprojectImageTo3D } from 'omai-engine/vision'
 * const Q = [[1, 0, 0, -1], [0, 1, 0, -1], [0, 0, 0, 100], [0, 0, 10, 0]]
 * reprojectImageTo3D([[2]], Q).shape // => [1, 1, 3]
 * ```
 */
export function reprojectImageTo3D(disparity: TensorLike, Q: TensorLike): Tensor {
  const QRows = toMatrix(Q, 'reprojectImageTo3D')
  const d = greyOf(disparity, 'reprojectImageTo3D')
  const q = (i: number, j: number): number => QRows[i]?.[j] ?? 0
  const out = new Float64Array(d.h * d.w * 3)
  for (let y = 0; y < d.h; y++)
    for (let x = 0; x < d.w; x++) {
      const v = d.data[y * d.w + x] ?? 0
      const hom = [0, 1, 2, 3].map((i) => q(i, 0) * x + q(i, 1) * y + q(i, 2) * v + q(i, 3))
      const W = hom[3] ?? 1
      for (let k = 0; k < 3; k++) out[(y * d.w + x) * 3 + k] = (hom[k] ?? 0) / W
    }
  return imageTensor(out, d.h, d.w, 3)
}
