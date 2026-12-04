// The rank filters (median, minimum, maximum, any rank or percentile in a box), pinned bit for bit: they decoded the position of every
// window element for every pixel and sorted the window, and now gather each window from a border-extended copy and select the element
// of its rank. The pins were taken from the code before the change; each is the hash of a group of results, and a failure lists them.
// The windows are also compared with a plain sort of the window read through the border rule of a padded copy of the array.
import { afterAll, describe, expect, it } from 'vitest'
import { bitsPin, hashOf } from '../../../testing/pins.ts'
import { type BorderMode, extendIndex, padModeOf } from '../../numerics/convolution/index.ts'
import { key, uniform } from '../../random/index.ts'
import { fromStorage, type Tensor, tensor, toFlat, type Value } from '../../tensor/index.ts'
import * as I from './index.ts'

const PINS: Record<string, string> = {
  'median-min-max/reflect': 'e8f1c1e675d2885c',
  'median-min-max/mirror': '4c4c9815ae5a21a9',
  'median-min-max/nearest': 'fe775858a51a910a',
  'median-min-max/wrap': 'ae74e757e9e620f3',
  'median-min-max/constant': '55c63f05d1803bb9',
  'rank-percentile/reflect': '9ecb3949e3a1df91',
  'rank-percentile/mirror': '35cccb27b6539067',
  'rank-percentile/nearest': '22b1d555b6edf599',
  'rank-percentile/wrap': 'e727b9812f7815b5',
  'rank-percentile/constant': 'f32238918e65eda7',
  'dims/reflect': '95f35e1a8e501d38',
  'dims/mirror': '2e83e1b2b9150fca',
  'dims/nearest': '85714c9aa90853e4',
  'dims/wrap': 'b27aac25610bfa7d',
  'dims/constant': '16adcc63721d48a1',
  special: 'd8759a0af8d3d848',
  zeros: '99ce5e267e76328e',
  dtypes: '992cdd1ffa8602b9',
  'bilateral/reflect': '3179fdfb85813e67',
  'bilateral/mirror': '82d86403be4405ff',
  'bilateral/nearest': 'd1cf5ee29c3c1984',
  'bilateral/wrap': '1b45b42247646ffc',
  'bilateral/constant': '6f81270a2584bbe4',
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

/** Values in steps of 1/8 from -1/2 to 1/2 (many ties, zeros of both signs) in the given shape. */
function noise(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 8) / 8 - 0.5),
    [...shape],
    'float64',
  )
}

const MODES: readonly BorderMode[] = ['reflect', 'mirror', 'nearest', 'wrap', 'constant']
const IMG = noise(1, [19, 23])
const VOL = noise(2, [6, 7, 5])
const VEC = noise(3, [40])
const SIZES: readonly (number | readonly number[])[] = [1, 2, 3, [3, 5], [4, 1], 5, [1, 7]]

describe('rank filters keep their bits', () => {
  it('median, minimum and maximum over every border and size', () => {
    for (const mode of MODES)
      pins(`median-min-max/${mode}`, (add) => {
        for (const size of SIZES) {
          const options = { mode, cval: 0.375 }
          add(`median/${size}`, I.medianFilter(IMG, size, options))
          add(`min/${size}`, I.minimumFilter(IMG, size, options))
          add(`max/${size}`, I.maximumFilter(IMG, size, options))
        }
        add('median/origin', I.medianFilter(IMG, [3, 4], { mode, origin: [1, -2] }))
        add('max/origin', I.maximumFilter(IMG, 4, { mode, origin: -2 }))
      })
  })

  it('any rank and percentile', () => {
    for (const mode of MODES)
      pins(`rank-percentile/${mode}`, (add) => {
        add('rank/0', I.rankFilter(IMG, 0, 3, { mode }))
        add('rank/2', I.rankFilter(IMG, 2, [3, 3], { mode }))
        add('rank/-1', I.rankFilter(IMG, -1, 5, { mode }))
        add('rank/-3', I.rankFilter(IMG, -3, [2, 4], { mode, origin: [0, 1] }))
        for (const p of [0, 10, 50, 90, 100, -25]) add(`percentile/${p}`, I.percentileFilter(IMG, p, [3, 5], { mode }))
      })
  })

  it('one-dimensional and three-dimensional arrays', () => {
    for (const mode of MODES)
      pins(`dims/${mode}`, (add) => {
        add('vec/median', I.medianFilter(VEC, 7, { mode }))
        add('vec/min', I.minimumFilter(VEC, 4, { mode }))
        add('vec/rank', I.rankFilter(VEC, 1, 6, { mode, origin: -1 }))
        add('vol/median', I.medianFilter(VOL, [3, 3, 3], { mode }))
        add('vol/max', I.maximumFilter(VOL, [2, 3, 1], { mode }))
        add('vol/percentile', I.percentileFilter(VOL, 30, [3, 1, 2], { mode }))
        add('vol/size', I.medianFilter(VOL, 3, { mode }))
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
      [19, 23],
      'float64',
    )
    const zeros = fromStorage(
      Float64Array.from(toFlat(IMG), (v, i) => (i % 3 === 0 ? -0 : i % 3 === 1 ? 0 : v * 0 + (i % 5 === 0 ? 0.5 : 0))),
      [19, 23],
      'float64',
    )
    for (const [name, x] of [
      ['special', special],
      ['zeros', zeros],
    ] as const)
      pins(name, (add) => {
        add('median', I.medianFilter(x, 3))
        add('median5', I.medianFilter(x, [5, 3], { mode: 'nearest' }))
        add('min', I.minimumFilter(x, 3))
        add('max', I.maximumFilter(x, [3, 5]))
        add('rank', I.rankFilter(x, 1, 4, { mode: 'mirror' }))
        add('percentile', I.percentileFilter(x, 75, 3, { mode: 'wrap' }))
      })
  })

  it('single-precision, integer, empty and one-element inputs', () => {
    pins('dtypes', (add) => {
      add('f32', I.medianFilter(tensor(toFlat(IMG), { dtype: 'float32' }), 3))
      add(
        'int',
        I.maximumFilter(
          tensor(
            [
              [1, 2, 3, 4],
              [5, 6, 7, 9],
            ],
            { dtype: 'int32' },
          ),
          3,
        ),
      )
      add('empty', I.medianFilter(tensor([[], []]), 3))
      add('one', I.medianFilter(tensor([[3]]), 5, { mode: 'reflect' }))
      add('one-mirror', I.minimumFilter(tensor([[3]]), 5, { mode: 'mirror' }))
      add('long-window', I.medianFilter(tensor([[1, 5, 2]]), [1, 9], { mode: 'wrap' }))
    })
  })

  it('the bilateral filter over every border, grey and colour', () => {
    const grey = noise(7, [11, 14])
    const rgb = noise(8, [7, 9, 3])
    for (const mode of MODES)
      pins(`bilateral/${mode}`, (add) => {
        add('grey', I.bilateralFilter(grey, { mode, cval: 0.2 }))
        add('grey/wide', I.bilateralFilter(grey, { mode, winSize: 7, sigmaSpatial: 2, sigmaColor: 0.3 }))
        add('grey/even', I.bilateralFilter(grey, { mode, winSize: 4, sigmaColor: 0.5 }))
        add('rgb', I.bilateralFilter(rgb, { mode, sigmaSpatial: 1.5 }))
        add('small', I.bilateralFilter(noise(9, [2, 3]), { mode, winSize: 9, sigmaColor: 0.4 }))
      })
  })

  it('rejects a rank out of range and a percentile out of range', () => {
    expect(() => I.rankFilter(IMG, 9, 3)).toThrow()
    expect(() => I.rankFilter(IMG, -10, 3)).toThrow()
    expect(() => I.percentileFilter(IMG, 101, 3)).toThrow()
    expect(() => I.medianFilter(IMG, [3])).toThrow()
  })
})

describe('rank filters against a plain window sort', () => {
  /** The filter of an array by definition: the window around each element through the border rule, sorted. */
  function reference(
    x: Tensor<'float64'>,
    size: readonly number[],
    origin: readonly number[],
    mode: BorderMode,
    rank: (n: number) => number,
  ): number[] {
    const [h, w] = x.shape as [number, number]
    const data = toFlat(x)
    const pad = padModeOf(mode)
    const out: number[] = []
    for (let y = 0; y < h; y++)
      for (let c = 0; c < w; c++) {
        const win: number[] = []
        for (let dy = 0; dy < (size[0] ?? 1); dy++)
          for (let dx = 0; dx < (size[1] ?? 1); dx++) {
            const yy = extendIndex(y + dy - Math.floor((size[0] ?? 1) / 2) - (origin[0] ?? 0), h, pad)
            const xx = extendIndex(c + dx - Math.floor((size[1] ?? 1) / 2) - (origin[1] ?? 0), w, pad)
            win.push(yy < 0 || xx < 0 ? 0 : (data[yy * w + xx] ?? 0))
          }
        win.sort((p, q) => p - q)
        out.push(win[rank(win.length)] ?? Number.NaN)
      }
    return out
  }

  it('the median, minimum and maximum over odd and even boxes and origins', () => {
    for (const mode of MODES)
      for (const [size, origin] of [
        [
          [3, 3],
          [0, 0],
        ],
        [
          [4, 2],
          [1, -1],
        ],
        [
          [5, 1],
          [-2, 0],
        ],
        [
          [2, 6],
          [0, 2],
        ],
      ] as const) {
        expect(toFlat(I.medianFilter(IMG, size, { mode, origin })), `median ${mode} ${size}`).toEqual(
          reference(IMG, size, origin, mode, (n) => Math.floor(n / 2)),
        )
        expect(toFlat(I.minimumFilter(IMG, size, { mode, origin })), `min ${mode} ${size}`).toEqual(
          reference(IMG, size, origin, mode, () => 0),
        )
        expect(toFlat(I.maximumFilter(IMG, size, { mode, origin })), `max ${mode} ${size}`).toEqual(
          reference(IMG, size, origin, mode, (n) => n - 1),
        )
        expect(toFlat(I.rankFilter(IMG, 1, size, { mode, origin })), `rank ${mode} ${size}`).toEqual(
          reference(IMG, size, origin, mode, () => 1),
        )
      }
  })
})
