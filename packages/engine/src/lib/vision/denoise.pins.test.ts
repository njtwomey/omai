// Denoising and the guided filter, pinned bit for bit: the patch distances of non-local means were read through a mirroring closure and are now read
// from a copy of the image extended by the patch's half width; the other steps were closures over typed arrays and are plain loops. The
// pins were taken from the code before the change; each is the hash of a group of results, and a failure lists them.
import { afterAll, describe, expect, it } from 'vitest'
import { bitsPin, hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { fromStorage, type Tensor, toFlat, type Value } from '../tensor/index.ts'
import * as V from './index.ts'

const PINS: Record<string, string> = {
  nlm: 'cd9ea2ea649cb400',
  'tv-diffusion-guided': '31242e619f31e425',
  inpaint: 'f216aa48bf6e19a0',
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

describe('denoising keeps its bits', () => {
  const grey = picture(1, [20, 24])
  const rgb = picture(2, [12, 13, 3])

  // The pictures are in steps of 1/64, so every patch distance is exact in binary: the running sums and the direct sums, and the code
  // before either, give the same bits.
  for (const windowSums of ['running', 'direct'] as const)
    it(`non-local means of grey and colour images (${windowSums} patch sums)`, () => {
      pins('nlm', (add) => {
        add('grey/default', V.nonLocalMeans(grey, { windowSums }))
        add('grey/3-2', V.nonLocalMeans(grey, { patchSize: 3, searchRadius: 2, h: 0.2, windowSums }))
        add('grey/sigma', V.nonLocalMeans(grey, { patchSize: 5, searchRadius: 3, h: 0.15, sigma: 0.05, windowSums }))
        add('grey/even-patch', V.nonLocalMeans(grey, { patchSize: 4, searchRadius: 2, windowSums }))
        add('rgb', V.nonLocalMeans(rgb, { patchSize: 3, searchRadius: 3, h: 0.3, windowSums }))
        add('wide-patch', V.nonLocalMeans(picture(3, [5, 6]), { patchSize: 9, searchRadius: 8, windowSums }))
        add('two-rows', V.nonLocalMeans(picture(4, [2, 3]), { patchSize: 5, searchRadius: 4, windowSums }))
        add(
          'flat',
          V.nonLocalMeans(fromStorage(new Float64Array(12).fill(0.25), [3, 4], 'float64'), {
            searchRadius: 2,
            windowSums,
          }),
        )
      })
    })

  it('total-variation denoising, anisotropic diffusion and the guided filter', () => {
    pins('tv-diffusion-guided', (add) => {
      add('tv/grey', V.denoiseTvChambolle(grey, { weight: 0.1 }))
      add('tv/rgb', V.denoiseTvChambolle(rgb, { weight: 0.3, maxIter: 30 }))
      add('diffusion', V.anisotropicDiffusion(grey, { steps: 6 }))
      add('guided/self', V.guidedFilter(grey, grey, { radius: 2 }))
      add('guided/other', V.guidedFilter(grey, picture(5, [20, 24]), { radius: 1, eps: 0.001 }))
    })
  })

  it('an image one pixel high or wide is filtered: its mirroring no longer loops for ever', () => {
    const row = V.nonLocalMeans(fromStorage(Float64Array.from([0.25, 0.25, 0.25, 0.25]), [1, 4], 'float64'), {
      patchSize: 3,
      searchRadius: 2,
    })
    expect(row.shape).toEqual([1, 4])
    expect(toFlat(row)).toEqual([0.25, 0.25, 0.25, 0.25])
    const column = V.nonLocalMeans(fromStorage(Float64Array.from([0.5, 0.1, 0.9]), [3, 1], 'float64'), {
      patchSize: 5,
      searchRadius: 1,
    })
    expect(toFlat(column).every(Number.isFinite)).toBe(true)
    expect(V.nonLocalMeans(fromStorage(Float64Array.from([0.4]), [1, 1], 'float64'), { patchSize: 3 }).shape).toEqual([
      1, 1,
    ])
  })

  it('inpainting', () => {
    const mask = fromStorage(
      Float64Array.from({ length: 20 * 24 }, (_, i) => (i % 24 > 8 && i % 24 < 13 && i > 100 && i < 300 ? 1 : 0)),
      [20, 24],
      'float64',
    )
    pins('inpaint', (add) => {
      add('grey', V.inpaint(grey, mask))
      add(
        'rgb',
        V.inpaint(
          rgb,
          fromStorage(
            Float64Array.from({ length: 12 * 13 }, (_, i) => (i % 13 === 4 ? 1 : 0)),
            [12, 13],
            'float64',
          ),
          { maxIter: 40 },
        ),
      )
    })
  })
})
