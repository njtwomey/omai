// Grey-scale morphology (erosion, dilation and what is built from them), pinned bit for bit: each output read every footprint cell through
// the border rule one axis at a time, and now reads the cells at fixed offsets from a copy of the array extended once. The pins were taken
// from the code before the change; each is the hash of a group of results, and a failure lists them.
import { afterAll, describe, expect, it } from 'vitest'
import { bitsPin, hashOf } from '../../../testing/pins.ts'
import type { BorderMode } from '../../numerics/convolution/index.ts'
import { key, uniform } from '../../random/index.ts'
import { fromStorage, type Tensor, tensor, toFlat, type Value } from '../../tensor/index.ts'
import * as I from './index.ts'

const PINS: Record<string, string> = {
  'grey/reflect': '2e62afeddaa8a635',
  'grey/mirror': '62fb92d9c4ca31e3',
  'grey/nearest': '2e62afeddaa8a635',
  'grey/wrap': '8b6ad9ca4e6731c6',
  'grey/constant': 'fa988f24c3c1cc8c',
  'footprint/reflect': 'aed1fd54999beb42',
  'footprint/mirror': 'c1256d99c9fc2075',
  'footprint/nearest': '31b8760fa7cf8df5',
  'footprint/wrap': 'f55ef3374e15e6af',
  'footprint/constant': 'a7a91035101083a7',
  special: 'b2c13d2265d67050',
  dtypes: 'cd00efba5175a8fa',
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

/** Values in steps of 1/8 from -1/2 to 1/2 (many ties, zeros) in the given shape. */
function noise(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 8) / 8 - 0.5),
    [...shape],
    'float64',
  )
}

const MODES: readonly BorderMode[] = ['reflect', 'mirror', 'nearest', 'wrap', 'constant']
const IMG = noise(1, [15, 18])
const VOL = noise(2, [5, 6, 7])
const VEC = noise(3, [23])
const CROSS = tensor([
  [0, 1, 0],
  [1, 1, 1],
  [0, 1, 0],
])
const DIAGONAL = tensor([
  [1, 0, 0, 1],
  [0, 1, 1, 0],
])

describe('grey morphology keeps its bits', () => {
  it('erosion, dilation, opening and closing over every border and size', () => {
    for (const mode of MODES)
      pins(`grey/${mode}`, (add) => {
        for (const size of [1, 2, 3, [2, 4], 5] as const) {
          const options = { size, mode, cval: 0.375 }
          add(`erosion/${size}`, I.greyErosion(IMG, options))
          add(`dilation/${size}`, I.greyDilation(IMG, options))
          add(`opening/${size}`, I.greyOpening(IMG, options))
          add(`closing/${size}`, I.greyClosing(IMG, options))
        }
        add('gradient', I.morphologicalGradient(IMG, { size: 3, mode }))
        add('tophats', I.whiteTophat(IMG, { size: 4, mode }), I.blackTophat(IMG, { size: 4, mode }))
      })
  })

  it('footprints, origins and other ranks', () => {
    for (const mode of MODES)
      pins(`footprint/${mode}`, (add) => {
        add('cross', I.greyErosion(IMG, { footprint: CROSS, mode }), I.greyDilation(IMG, { footprint: CROSS, mode }))
        add(
          'diagonal',
          I.greyErosion(IMG, { footprint: DIAGONAL, mode }),
          I.greyDilation(IMG, { footprint: DIAGONAL, mode }),
        )
        add(
          'origin',
          I.greyErosion(IMG, { size: 4, origin: [1, -1], mode }),
          I.greyDilation(IMG, { size: 3, origin: -1, mode }),
        )
        add('vec', I.greyErosion(VEC, { size: 4, mode }), I.greyDilation(VEC, { size: 5, mode }))
        add('vol', I.greyDilation(VOL, { size: [3, 3, 1], mode }), I.greyErosion(VOL, { size: 2, mode }))
      })
  })

  it('NaN, infinities and the two zeros', () => {
    const special = fromStorage(
      Float64Array.from(toFlat(IMG), (v, i) =>
        i % 29 === 7
          ? Number.NaN
          : i % 37 === 3
            ? Number.POSITIVE_INFINITY
            : i % 41 === 5
              ? Number.NEGATIVE_INFINITY
              : v,
      ),
      [15, 18],
      'float64',
    )
    const zeros = fromStorage(
      Float64Array.from(toFlat(IMG), (v, i) => (i % 3 === 0 ? -0 : i % 3 === 1 ? 0 : v * 0)),
      [15, 18],
      'float64',
    )
    pins('special', (add) => {
      for (const [name, x] of [
        ['nan', special],
        ['zeros', zeros],
      ] as const) {
        add(`${name}/erosion`, I.greyErosion(x, { size: 3 }))
        add(`${name}/dilation`, I.greyDilation(x, { size: [3, 2], mode: 'wrap' }))
        add(`${name}/opening`, I.greyOpening(x, { size: 3, mode: 'nearest' }))
      }
    })
  })

  it('integer, single-precision, empty and one-element inputs', () => {
    pins('dtypes', (add) => {
      add(
        'int',
        I.greyDilation(
          tensor(
            [
              [1, 2, 3, 4],
              [5, 6, 7, 9],
            ],
            { dtype: 'int32' },
          ),
          { size: 3 },
        ),
      )
      add('f32', I.greyErosion(tensor(toFlat(IMG), { dtype: 'float32' }), { size: 3 }))
      add('empty', I.greyErosion(tensor([[], []]), { size: 3 }))
      add(
        'one',
        I.greyDilation(tensor([[3]]), { size: 5, mode: 'reflect' }),
        I.greyErosion(tensor([[3]]), { size: 5, mode: 'mirror' }),
      )
    })
  })
})
