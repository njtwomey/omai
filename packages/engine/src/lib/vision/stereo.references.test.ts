// Stereo matching against its definition: block matching picks, for each pixel, the disparity whose window cost over the right image is
// least (written out here as a double loop over the cost volume), the disparity it returns is that winner moved by a sub-pixel
// refinement of at most half a pixel, a planted disparity is recovered by every cost and both ways of summing the window costs, and the
// left-right check only withdraws disparities. The golden test holds the matchers to OpenCV; stereo.running.test.ts compares the two ways
// of summing.
import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

const tex = (x: number, y: number): number =>
  0.5 + 0.25 * Math.sin(x * 1.3) * Math.cos(y * 0.7) + 0.2 * Math.sin(x * 0.4 + y)

/** A textured left image and the right image seen with a disparity of two to four pixels, plus a little noise. */
function pair(seed: number, h: number, w: number): { left: Tensor<'float64'>; right: Tensor<'float64'> } {
  const n = toFlat(uniform(key(seed), [2 * h * w]))
  const left = new Float64Array(h * w)
  const right = new Float64Array(h * w)
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const d = 2 + (x > w / 2 ? 2 : 0)
      left[y * w + x] = tex(x, y) + 0.02 * (n[y * w + x] ?? 0)
      right[y * w + x] = tex(x + d, y) + 0.02 * (n[h * w + y * w + x] ?? 0)
    }
  return { left: fromStorage(left, [h, w], 'float64'), right: fromStorage(right, [h, w], 'float64') }
}

/** The same texture seen with a given disparity everywhere: right(x) = left(x + d), exactly. */
function planted(h: number, w: number, d: number): { left: Tensor<'float64'>; right: Tensor<'float64'> } {
  const left = Float64Array.from({ length: h * w }, (_, i) => tex(i % w, Math.floor(i / w)))
  const right = Float64Array.from({ length: h * w }, (_, i) => tex((i % w) + d, Math.floor(i / w)))
  return { left: fromStorage(left, [h, w], 'float64'), right: fromStorage(right, [h, w], 'float64') }
}

const SUMS = ['direct', 'running'] as const

describe.each(SUMS)('block matching (%s window sums)', (windowSums) => {
  const { left, right } = pair(1, 22, 31)
  const [h, w] = [22, 31]
  const L = toFlat(left)
  const R = toFlat(right)

  /** The least-cost disparity of each pixel (the smallest on ties) over a window of the replicated images. */
  function winner(y: number, x: number, half: number, dmin: number, nd: number, cost: 'sad' | 'ssd'): number {
    const at = (img: readonly number[], yy: number, xx: number): number =>
      img[Math.min(Math.max(yy, 0), h - 1) * w + Math.min(Math.max(xx, 0), w - 1)] as number
    let best = dmin
    let top = Number.POSITIVE_INFINITY
    for (let d = dmin; d < dmin + nd; d++) {
      let total = 0
      for (let i = -half; i <= half; i++)
        for (let j = -half; j <= half; j++) {
          const diff = at(L, y + i, x + j) - at(R, y + i, x + j - d)
          total += cost === 'sad' ? Math.abs(diff) : diff * diff
        }
      if (total < top) {
        top = total
        best = d
      }
    }
    return best
  }

  it.each([
    ['sad', 1],
    ['sad', 3],
    ['sad', 5],
    ['ssd', 3],
    ['ssd', 7],
  ] as const)(
    '%s with a window of %i: the disparity is the least-cost one, moved by under half a pixel',
    (cost, blockSize) => {
      const nd = 8
      const half = Math.floor(blockSize / 2)
      const got = toFlat(
        V.blockMatching(left, right, { cost, blockSize, numDisparities: nd, lrCheck: false, windowSums }),
      )
      // Away from the left edge, where every disparity of the range has its window inside the image.
      for (let y = half; y < h - half; y++)
        for (let x = nd + half; x < w - half; x++) {
          const want = winner(y, x, half, 0, nd, cost)
          expect(Math.abs((got[y * w + x] as number) - want), `${cost}/${blockSize} at ${y},${x}`).toBeLessThanOrEqual(
            0.5 + 1e-9,
          )
        }
    },
  )

  it('a planted disparity is recovered by every cost, and so is a negative one with a range that holds it', () => {
    const p = planted(24, 40, 3)
    for (const cost of ['sad', 'ssd', 'ncc'] as const) {
      const d = toFlat(V.blockMatching(p.left, p.right, { cost, blockSize: 5, numDisparities: 8, windowSums }))
      for (let y = 4; y < 20; y++)
        for (let x = 12; x < 36; x++)
          expect(Math.abs((d[y * 40 + x] as number) - 3), `${cost} ${y},${x}`).toBeLessThan(0.2)
    }
    const q = planted(24, 40, -2)
    const d = toFlat(
      V.blockMatching(q.left, q.right, {
        minDisparity: -3,
        numDisparities: 9,
        blockSize: 5,
        lrCheck: false,
        windowSums,
      }),
    )
    for (let y = 4; y < 20; y++)
      for (let x = 8; x < 32; x++) expect(Math.abs((d[y * 40 + x] as number) + 2)).toBeLessThan(0.2)
  })

  it('the pair with two disparities is recovered on both sides of the seam', () => {
    const d = toFlat(V.blockMatching(left, right, { numDisparities: 10, windowSums }))
    let near2 = 0
    let near4 = 0
    for (let y = 3; y < h - 3; y++) {
      for (let x = 12; x < 12 + 3; x++) if (Math.abs((d[y * w + x] as number) - 2) < 0.75) near2++
      for (let x = 24; x < 28; x++) if (Math.abs((d[y * w + x] as number) - 4) < 0.75) near4++
    }
    expect(near2).toBeGreaterThan(0.8 * 3 * (h - 6))
    expect(near4).toBeGreaterThan(0.8 * 4 * (h - 6))
  })

  it('the left-right check only withdraws disparities, and a looser tolerance withdraws fewer', () => {
    const open = toFlat(V.blockMatching(left, right, { lrCheck: false, numDisparities: 10, windowSums }))
    const strict = toFlat(V.blockMatching(left, right, { maxDiff: 0, numDisparities: 10, windowSums }))
    const loose = toFlat(V.blockMatching(left, right, { maxDiff: 2, numDisparities: 10, windowSums }))
    for (let i = 0; i < open.length; i++) {
      if ((strict[i] as number) >= 0) expect(strict[i]).toBe(open[i])
      if ((loose[i] as number) >= 0) expect(loose[i]).toBe(open[i])
      if ((strict[i] as number) >= 0) expect((loose[i] as number) >= 0).toBe(true)
    }
    expect(strict.filter((v) => v < 0).length).toBeGreaterThanOrEqual(loose.filter((v) => v < 0).length)
  })

  it("images smaller than the window, one pixel wide and constant give maps of the image's shape with valid or withdrawn entries", () => {
    const small = pair(2, 4, 5)
    const flat = fromStorage(new Float64Array(30).fill(0.5), [5, 6], 'float64')
    const column = V.blockMatching(
      fromStorage(Float64Array.from([0.1, 0.4, 0.2]), [3, 1], 'float64'),
      fromStorage(Float64Array.from([0.3, 0.4, 0.9]), [3, 1], 'float64'),
      { numDisparities: 2, windowSums },
    )
    const maps = [
      V.blockMatching(small.left, small.right, { blockSize: 9, numDisparities: 4, windowSums }),
      column,
      V.blockMatching(flat, flat, { numDisparities: 3, windowSums }),
      V.blockMatching(flat, flat, { cost: 'ncc', numDisparities: 3, windowSums }),
    ]
    expect(maps.map((m) => m.shape)).toEqual([
      [4, 5],
      [3, 1],
      [5, 6],
      [5, 6],
    ])
    for (const m of maps) for (const v of toFlat(m)) expect(Number.isFinite(v) && v >= -1).toBe(true)
    // With no texture every disparity costs the same: the smallest is taken, and agrees with itself on both sides.
    for (const v of toFlat(maps[2] as Tensor)) expect(v).toBe(0)
  })

  it('rejects images of different shapes', () => {
    expect(() => V.blockMatching(left, planted(22, 30, 1).right, { windowSums })).toThrow()
  })

  it.each([8, 4] as const)('semi-global matching along %i paths recovers a planted disparity', (paths) => {
    const p = planted(20, 30, 3)
    const d = toFlat(V.semiGlobalMatching(p.left, p.right, { numDisparities: 8, paths, windowSums }))
    let good = 0
    let total = 0
    for (let y = 3; y < 17; y++)
      for (let x = 10; x < 27; x++) {
        total++
        if (Math.abs((d[y * 30 + x] as number) - 3) < 0.75) good++
      }
    expect(good).toBeGreaterThan(0.9 * total)
  })

  it('semi-global matching with other penalties, no check and a negative range, and its check only withdraws', () => {
    const q = planted(20, 30, -2)
    const options = { numDisparities: 6, minDisparity: -3, P1: 0.5, P2: 2, blockSize: 5, windowSums }
    const open = toFlat(V.semiGlobalMatching(q.left, q.right, { ...options, lrCheck: false }))
    let good = 0
    for (let y = 3; y < 17; y++)
      for (let x = 6; x < 26; x++) if (Math.abs((open[y * 30 + x] as number) + 2) < 0.75) good++
    expect(good).toBeGreaterThan(0.9 * 14 * 20)
    const checked = toFlat(V.semiGlobalMatching(q.left, q.right, options))
    for (const [i, v] of checked.entries()) if (v >= 0 || v !== -1) expect(v === -1 || v === open[i]).toBe(true)
  })
})

describe('direct and running window sums find the same winners', () => {
  const { left, right } = pair(1, 22, 31)
  it('block matching, cost by cost, to the sub-pixel refinement', () => {
    for (const cost of ['sad', 'ssd', 'ncc'] as const) {
      const a = toFlat(V.blockMatching(left, right, { cost, numDisparities: 8, windowSums: 'direct' }))
      const b = toFlat(V.blockMatching(left, right, { cost, numDisparities: 8, windowSums: 'running' }))
      for (const [i, v] of a.entries()) expect(Math.abs((b[i] as number) - v), `${cost} ${i}`).toBeLessThan(1e-6)
    }
  })
})

describe('depth and 3-D points from a disparity map', () => {
  const d = V.blockMatching(...(Object.values(pair(1, 22, 31)) as [Tensor, Tensor]), { numDisparities: 8 })
  const disparity = toFlat(d)

  it('the depth is focal * baseline / disparity for positive disparities, and 0 elsewhere', () => {
    const depth = toFlat(V.disparityToDepth(d, 120, 0.1))
    for (const [i, v] of disparity.entries()) expect(depth[i] as number).toBeCloseTo(v > 0 ? 12 / v : 0, 12)
  })

  it('the points are Q [x, y, d, 1] dehomogenised', () => {
    const Q = [
      [1, 0, 0, -10],
      [0, 1, 0, -8],
      [0, 0, 0, 100],
      [0, 0, 0.1, 0],
    ]
    const pts = V.reprojectImageTo3D(d, Q)
    expect(pts.shape).toEqual([22, 31, 3])
    const got = toFlat(pts)
    for (let y = 0; y < 22; y++)
      for (let x = 0; x < 31; x++) {
        const v = disparity[y * 31 + x] as number
        const W = 0.1 * v
        if (!(Math.abs(W) > 1e-12)) continue
        const want = [(x - 10) / W, (y - 8) / W, 100 / W]
        for (let k = 0; k < 3; k++) expect(got[(y * 31 + x) * 3 + k] as number).toBeCloseTo(want[k] as number, 9)
      }
  })
})
