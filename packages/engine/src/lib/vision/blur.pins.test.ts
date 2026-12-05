// The OpenCV-style smoothing filters, pinned bit for bit: the entry copy of every vision function and the correlations underneath them
// changed from closures and sums of slices to loops over the storage. The pins were taken from the code before the change; each is
// the hash of a group of results, and a failure lists them.
import { afterAll, describe, expect, it } from 'vitest'
import { bitsPin, hashOf } from '../../testing/pins.ts'
import { key, uniform } from '../random/index.ts'
import { fromStorage, type Tensor, tensor, toFlat, type Value } from '../tensor/index.ts'
import * as V from './index.ts'

const PINS: Record<string, string> = {
  'gaussian/reflect101': 'c71472774f7a999f',
  'gaussian/replicate': 'e53ffc89c70bb615',
  'gaussian/reflect': '70b705d70ff46f81',
  'gaussian/constant': '19e07d077bd899e1',
  'gaussian/wrap': '8bcebdc6ee3a707c',
  'box-filter2d/reflect101': '03727f00934bd9a2',
  'box-filter2d/replicate': 'e6bb99a0927f23a0',
  'box-filter2d/reflect': '8c9d56bb97398101',
  'box-filter2d/constant': '9f349d486b27fd74',
  'box-filter2d/wrap': '0667fd836f823db3',
  median: '26d78480c306286a',
  inputs: 'c5c5f0c7a8fe0533',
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

/** A picture in [0, 1] in steps of 1/64 (so a median has ties), `[h, w]` or `[h, w, c]`. */
function picture(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 64) / 64),
    [...shape],
    'float64',
  )
}

const GREY = picture(1, [27, 33])
const RGB = picture(2, [15, 19, 3])
const BORDERS = ['reflect101', 'replicate', 'reflect', 'constant', 'wrap'] as const

describe('the smoothing filters keep their bits', () => {
  it('Gaussian blur of grey and colour images', () => {
    for (const border of BORDERS)
      pins(`gaussian/${border}`, (add) => {
        add('grey/3', V.gaussianBlur(GREY, [3, 3], 0, { border }))
        add('grey/5-sigma', V.gaussianBlur(GREY, [5, 5], 1.2, { border }))
        add('grey/derived', V.gaussianBlur(GREY, [0, 0], 2, { border }))
        add('grey/aniso', V.gaussianBlur(GREY, [7, 3], 1.5, { sigmaY: 0.7, border }))
        add('rgb/9', V.gaussianBlur(RGB, [9, 9], 0, { border }))
        add('rgb/11', V.gaussianBlur(RGB, [11, 5], 2.5, { border }))
      })
  })

  it('box blur, median blur and filter2D', () => {
    for (const border of BORDERS)
      pins(`box-filter2d/${border}`, (add) => {
        add('blur/3', V.blur(GREY, [3, 3], { border }))
        add('blur/5x2', V.blur(RGB, [5, 2], { border }))
        add(
          'filter2D/3',
          V.filter2D(
            GREY,
            tensor([
              [0, 1, 0],
              [1, -4, 1],
              [0, 1, 0],
            ]),
            { border },
          ),
        )
        add(
          'filter2D/even',
          V.filter2D(
            GREY,
            tensor([
              [1, 2],
              [3, 4],
            ]),
            { border },
          ),
        )
        add(
          'filter2D/rgb',
          V.filter2D(
            RGB,
            tensor([
              [1, 0, -1],
              [2, 0, -2],
              [1, 0, -1],
            ]),
            { border },
          ),
        )
      })
    pins('median', (add) => {
      add('grey/3', V.medianBlur(GREY, 3))
      add('grey/5', V.medianBlur(GREY, 5))
      add('rgb/3', V.medianBlur(RGB, 3))
      add('rgb/7', V.medianBlur(RGB, 7))
    })
  })

  it('images given as nested arrays, integers and single precision', () => {
    pins('inputs', (add) => {
      add(
        'nested',
        V.gaussianBlur(
          [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
          ],
          [3, 3],
          0,
        ),
      )
      add('f32', V.blur(fromStorage(Float32Array.from(toFlat(GREY)), [27, 33], 'float32'), [3, 3]))
      add(
        'int',
        V.medianBlur(
          tensor(
            [
              [1, 5, 2],
              [8, 3, 9],
              [4, 7, 6],
            ],
            { dtype: 'int32' },
          ),
          3,
        ),
      )
    })
  })
})
