// Stereo matching, pinned bit for bit, on each of the two ways the window costs are summed. The 'direct' pins are the old results: the window
// costs were summed through a clamping closure per pixel and disparity, then over a copy of each image extended by the window's half
// width, term for term in the same order; the pins were taken from the code before either change. The 'running' pins are the results of
// the running sums (the default), which differ from those in the last bit of some sub-pixel offsets (the images of this file are not
// exact in binary); `stereo.running.test.ts` compares the two. Each pin is the hash of a group of results, and a failure lists them.
import { afterAll, describe, expect, it } from 'vitest'
import { bitExact, bitsPin, hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { fromStorage, type Tensor, toFlat, type Value } from '../tensor/index.ts'
import * as V from './index.ts'

const PINS: Record<string, string> = {
  'direct/block/costs': 'd5d245314598a71d',
  'direct/block/options': 'd5ab936db06044c9',
  'direct/block/small': '502230389d9562ba',
  'direct/sgm': '07a1eb836492bf6f',
  'direct/depth': '76a05e5073a75eb8',
  'running/block/costs': '5c8f89610225e233',
  'running/block/options': '71c380f792e1d929',
  'running/block/small': 'cc9622a23745a3c4',
  'running/sgm': 'c460d0f38bd33d19',
  'running/depth': '1a00b5085df28c86',
}

const unset: string[] = []

/** Compare the hash of a group of results with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pins(name: string, group: (add: (label: string, ...xs: Value[]) => void) => void): void {
  const parts: string[] = []
  group((label, ...xs) => parts.push(`${label} ${bitsPin(xs)}`))
  const actual = hashOf(parts.join('\n'))
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, `${name}\n${parts.join('\n')}`).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

/** A picture in [0, 1] in steps of 1/64, `[h, w]` or `[h, w, c]`. */
function picture(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 64) / 64),
    [...shape],
    'float64',
  )
}

/** A textured left image and the right image seen with a disparity of two to four pixels, plus a little noise. */
function pair(seed: number, h: number, w: number): { left: Tensor<'float64'>; right: Tensor<'float64'> } {
  const n = toFlat(uniform(key(seed), [2 * h * w]))
  const tex = (x: number, y: number): number =>
    0.5 + 0.25 * Math.sin(x * 1.3) * Math.cos(y * 0.7) + 0.2 * Math.sin(x * 0.4 + y)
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

for (const sums of ['direct', 'running'] as const) {
  /** The pins of one way of summing the window costs: the group's name with the way in front. */
  const pin = (name: string, group: (add: (label: string, ...xs: Value[]) => void) => void): void =>
    pins(`${sums}/${name}`, group)

  describe.skipIf(!bitExact)(`stereo matching keeps its bits (${sums} window sums)`, () => {
    const { left, right } = pair(1, 22, 31)

    it('block matching under each cost, window and search range', () => {
      pin('block/costs', (add) => {
        for (const cost of ['sad', 'ssd', 'ncc'] as const)
          for (const blockSize of [1, 3, 5, 7])
            add(
              `${cost}/${blockSize}`,
              V.blockMatching(left, right, { cost, blockSize, numDisparities: 8, windowSums: sums }),
            )
      })
      pin('block/options', (add) => {
        add('no-check', V.blockMatching(left, right, { lrCheck: false, numDisparities: 10, windowSums: sums }))
        add('check-2', V.blockMatching(left, right, { maxDiff: 2, numDisparities: 10, windowSums: sums }))
        add('negative', V.blockMatching(left, right, { minDisparity: -3, numDisparities: 9, windowSums: sums }))
        add('wide', V.blockMatching(left, right, { numDisparities: 40, blockSize: 5, windowSums: sums }))
        add('large-window', V.blockMatching(left, right, { blockSize: 15, numDisparities: 6, windowSums: sums }))
      })
    })

    it('images smaller than the window, one pixel wide and constant', () => {
      const small = pair(2, 4, 5)
      const flat = fromStorage(new Float64Array(30).fill(0.5), [5, 6], 'float64')
      pin('block/small', (add) => {
        add('window-9', V.blockMatching(small.left, small.right, { blockSize: 9, numDisparities: 4, windowSums: sums }))
        add(
          'one-column',
          V.blockMatching(
            fromStorage(Float64Array.from([0.1, 0.4, 0.2]), [3, 1], 'float64'),
            fromStorage(Float64Array.from([0.3, 0.4, 0.9]), [3, 1], 'float64'),
            { numDisparities: 2, windowSums: sums },
          ),
        )
        add(
          'constant',
          V.blockMatching(flat, flat, { numDisparities: 3, windowSums: sums }),
          V.blockMatching(flat, flat, { cost: 'ncc', numDisparities: 3, windowSums: sums }),
        )
      })
    })

    it('semi-global matching along four and eight paths', () => {
      const p = pair(3, 14, 20)
      pin('sgm', (add) => {
        add('eight', V.semiGlobalMatching(p.left, p.right, { numDisparities: 8, windowSums: sums }))
        add('four', V.semiGlobalMatching(p.left, p.right, { numDisparities: 8, paths: 4, windowSums: sums }))
        add(
          'penalties',
          V.semiGlobalMatching(p.left, p.right, {
            numDisparities: 6,
            P1: 0.5,
            P2: 2,
            blockSize: 5,
            lrCheck: false,
            windowSums: sums,
          }),
        )
        add(
          'negative',
          V.semiGlobalMatching(p.left, p.right, { numDisparities: 6, minDisparity: -2, windowSums: sums }),
        )
      })
    })

    it('depth and 3-D points from a disparity map', () => {
      const d = V.blockMatching(left, right, { numDisparities: 8, windowSums: sums })
      pin('depth', (add) => {
        add('depth', V.disparityToDepth(d, 120, 0.1))
        add(
          'points',
          V.reprojectImageTo3D(d, [
            [1, 0, 0, -10],
            [0, 1, 0, -8],
            [0, 0, 0, 100],
            [0, 0, 0.1, 0],
          ]),
        )
      })
    })

    it('rejects images of different shapes', () => {
      expect(() => V.blockMatching(left, picture(9, [22, 30]), { windowSums: sums })).toThrow()
    })
  })
}
