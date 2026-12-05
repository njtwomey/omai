// Stereo matching by running window sums against the direct sums: bit for bit where the costs are exact in binary, to the last bits of the
// sub-pixel offset elsewhere, with the winners and the tie rule of the direct sums, and the fall-backs to the direct sums.
import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { RUNS } from '../../testing/arbitrary.ts'
import { key, uniform } from '../random/index.ts'
import { fromStorage, type Tensor, toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

/** A textured left image and the right image seen with a disparity of two to four pixels, plus a little noise; in steps of `step` if given. */
function pair(
  seed: number,
  h: number,
  w: number,
  step?: number,
): { left: Tensor<'float64'>; right: Tensor<'float64'> } {
  const n = toFlat(uniform(key(seed), [2 * h * w]))
  const q = (v: number): number => (step === undefined ? v : Math.round(v / step) * step)
  const tex = (x: number, y: number): number =>
    0.5 + 0.25 * Math.sin(x * 1.3) * Math.cos(y * 0.7) + 0.2 * Math.sin(x * 0.4 + y)
  const left = new Float64Array(h * w)
  const right = new Float64Array(h * w)
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const d = 2 + (x > w / 2 ? 2 : 0)
      left[y * w + x] = q(tex(x, y) + 0.02 * (n[y * w + x] ?? 0))
      right[y * w + x] = q(tex(x + d, y) + 0.02 * (n[h * w + y * w + x] ?? 0))
    }
  return { left: fromStorage(left, [h, w], 'float64'), right: fromStorage(right, [h, w], 'float64') }
}

/** An image from a function of the column, the row and the index. */
function image(h: number, w: number, f: (x: number, y: number, i: number) => number): Tensor<'float64'> {
  const a = new Float64Array(h * w)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) a[y * w + x] = f(x, y, y * w + x)
  return fromStorage(a, [h, w], 'float64')
}

/** The largest distance between two maps (infinity where one is -1, the invalid disparity, and the other is not). */
function farthest(a: Tensor, b: Tensor): number {
  const x = toFlat(a)
  const y = toFlat(b)
  expect(x.length).toBe(y.length)
  let d = 0
  for (let i = 0; i < x.length; i++) d = Math.max(d, Math.abs((x[i] ?? 0) - (y[i] ?? 0)))
  return d
}

/** Whether two maps are the same bit for bit. */
function identical(a: Tensor, b: Tensor): boolean {
  const x = toFlat(a)
  const y = toFlat(b)
  return x.length === y.length && x.every((v, i) => Object.is(v, y[i]))
}

const COSTS = ['sad', 'ssd'] as const

describe('block matching by running sums', () => {
  it('is the direct result to the bit when the costs are exact in binary', () => {
    const { left, right } = pair(1, 22, 31, 1 / 64)
    for (const cost of COSTS)
      for (const blockSize of [1, 3, 5, 9, 15])
        for (const extra of [{}, { lrCheck: false }, { minDisparity: -3 }, { numDisparities: 40 }, { maxDiff: 2 }]) {
          const o = { cost, blockSize, numDisparities: 10, ...extra }
          const a = V.blockMatching(left, right, { ...o, windowSums: 'running' })
          const b = V.blockMatching(left, right, { ...o, windowSums: 'direct' })
          expect(identical(a, b), `${cost} ${blockSize} ${JSON.stringify(extra)}`).toBe(true)
        }
  })

  it('keeps every integer disparity and the sub-pixel offset to 3e-9 on arbitrary images', () => {
    const { left, right } = pair(2, 40, 60)
    let worst = 0
    for (const cost of COSTS)
      for (const blockSize of [3, 5, 7, 9, 15])
        for (const numDisparities of [8, 40]) {
          for (const lrCheck of [true, false]) {
            const o = { cost, blockSize, numDisparities, lrCheck }
            const gap = farthest(
              V.blockMatching(left, right, { ...o, windowSums: 'running' }),
              V.blockMatching(left, right, { ...o, windowSums: 'direct' }),
            )
            worst = Math.max(worst, gap)
          }
        }
    // A disparity that changed would move a pixel by 0.5 at least (and an invalid one by more than 1): the gaps are the last bits.
    expect(worst).toBeLessThan(3e-9)
  })

  it('breaks ties as the direct sums do: plateaus, repeated textures and flat images', () => {
    const w = 50
    const h = 30
    const plateau = (shift: number) =>
      image(h, w, (x, y) => (x + shift < 20 ? 0.1 : x + shift < 35 ? 0.3 : 0.7) + (y > 15 ? 0.2 : 0))
    const periodic = (shift: number) => image(h, w, (x, y) => 0.1 * (((x + shift) % 4) + 0.3 * (y % 3)))
    const sparse = (shift: number) => image(h, w, (x) => ((x + shift) % 11 === 3 ? 0.37 : 0))
    const u = toFlat(uniform(key(9), [h * w]))
    const spikes = (shift: number) =>
      image(h, w, (x, y, i) => (x + shift === 25 && y === 15 ? 1e9 : (u[i] ?? 0) * 0.01))
    for (const [name, a, b] of [
      ['plateau', plateau(0), plateau(3)],
      ['periodic', periodic(0), periodic(2)],
      ['sparse', sparse(0), sparse(2)],
      ['spikes', spikes(0), spikes(2)],
    ] as const)
      for (const cost of COSTS)
        for (const blockSize of [3, 5, 9]) {
          const o = { cost, blockSize, numDisparities: 12 }
          const gap = farthest(
            V.blockMatching(a, b, { ...o, windowSums: 'running' }),
            V.blockMatching(a, b, { ...o, windowSums: 'direct' }),
          )
          expect(gap, `${name} ${cost} ${blockSize}`).toBeLessThan(3e-9)
        }
    // Constant images tie at every disparity: the lowest disparity wins, to the bit.
    const flat = image(h, w, () => 0.37)
    for (const cost of COSTS)
      expect(
        identical(
          V.blockMatching(flat, flat, { cost, numDisparities: 9, minDisparity: -2, windowSums: 'running' }),
          V.blockMatching(flat, flat, { cost, numDisparities: 9, minDisparity: -2, windowSums: 'direct' }),
        ),
      ).toBe(true)
  })

  it('takes the direct sums for normalised cross-correlation, images with a NaN or huge values, and windows of no pixels', () => {
    const { left, right } = pair(3, 16, 24)
    const same = (o: Parameters<typeof V.blockMatching>[2], a = left, b = right): boolean =>
      identical(
        V.blockMatching(a, b, { numDisparities: 6, ...o, windowSums: 'running' }),
        V.blockMatching(a, b, { numDisparities: 6, ...o, windowSums: 'direct' }),
      )
    expect(same({ cost: 'ncc' })).toBe(true)
    const withNaN = toFlat(left).slice()
    withNaN[100] = Number.NaN
    const nanLeft = fromStorage(Float64Array.from(withNaN), [16, 24], 'float64')
    expect(same({}, nanLeft, right)).toBe(true)
    const huge = fromStorage(
      Float64Array.from(toFlat(left), (v, i) => (i % 17 === 0 ? 1e200 : v)),
      [16, 24],
      'float64',
    )
    expect(same({ cost: 'ssd' }, huge, right)).toBe(true)
    expect(same({ blockSize: -3 })).toBe(true)
    expect(same({ minDisparity: 0.5 })).toBe(true)
  })

  it('holds for random pairs, windows and search ranges', () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: 500 }),
        fc.integer({ min: 4, max: 24 }),
        fc.integer({ min: 4, max: 30 }),
        fc.constantFrom(1, 3, 5, 7, 11),
        fc.integer({ min: 1, max: 12 }),
        fc.integer({ min: -4, max: 3 }),
        fc.constantFrom(...COSTS),
        (seed, h, w, blockSize, numDisparities, minDisparity, cost) => {
          const { left, right } = pair(seed, h, w)
          const o = { cost, blockSize, numDisparities, minDisparity }
          expect(
            farthest(
              V.blockMatching(left, right, { ...o, windowSums: 'running' }),
              V.blockMatching(left, right, { ...o, windowSums: 'direct' }),
            ),
          ).toBeLessThan(3e-9)
        },
      ),
      { numRuns: RUNS },
    )
  })
})

describe('semi-global matching by running sums', () => {
  it('is the direct result to the bit when the costs are exact in binary', () => {
    const { left, right } = pair(4, 14, 20, 1 / 64)
    for (const paths of [4, 8] as const)
      for (const blockSize of [3, 5]) {
        const o = { numDisparities: 8, paths, blockSize }
        expect(
          identical(
            V.semiGlobalMatching(left, right, { ...o, windowSums: 'running' }),
            V.semiGlobalMatching(left, right, { ...o, windowSums: 'direct' }),
          ),
        ).toBe(true)
      }
  })

  it('moves no disparity but the last bits of the sub-pixel offsets on arbitrary images', () => {
    const w = 50
    const h = 30
    const u = toFlat(uniform(key(6), [2 * h * w]))
    const tex = (x: number, y: number): number =>
      0.5 + 0.25 * Math.sin(x * 1.3) * Math.cos(y * 0.7) + 0.2 * Math.sin(x * 0.4 + y)
    const sets: [string, Tensor, Tensor][] = [
      [
        'noisy',
        image(h, w, (x, y, i) => tex(x, y) + 0.05 * (u[i] ?? 0)),
        image(h, w, (x, y, i) => tex(x + 3, y) + 0.05 * (u[h * w + i] ?? 0)),
      ],
      [
        'plateau',
        image(h, w, (x) => (x < 20 ? 0.1 : x < 35 ? 0.3 : 0.7)),
        image(h, w, (x) => (x + 3 < 20 ? 0.1 : x + 3 < 35 ? 0.3 : 0.7)),
      ],
      [
        'periodic',
        image(h, w, (x, y) => 0.1 * ((x % 4) + 0.3 * (y % 3))),
        image(h, w, (x, y) => 0.1 * (((x + 2) % 4) + 0.3 * (y % 3))),
      ],
      ['random', image(h, w, (_x, _y, i) => u[i] ?? 0), image(h, w, (_x, _y, i) => u[h * w + i] ?? 0)],
    ]
    for (const [name, a, b] of sets)
      for (const paths of [4, 8] as const)
        for (const blockSize of [3, 5]) {
          const o = { numDisparities: 10, paths, blockSize }
          const gap = farthest(
            V.semiGlobalMatching(a, b, { ...o, windowSums: 'running' }),
            V.semiGlobalMatching(a, b, { ...o, windowSums: 'direct' }),
          )
          expect(gap, `${name} ${paths} paths, window ${blockSize}`).toBeLessThan(1e-9)
        }
  })
})
