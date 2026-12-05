// The series features pinned bit for bit: the entropies inside them counted templates through a KD tree, and the set shares one
// spectrum and one autocovariance. Each pin is a hash of the whole feature vector of one series (names and every value, with the sign
// of a zero and the non-finite numbers kept). The series are noise, a trend with a seasonal part, values on a coarse grid (ties in
// every count), a flat series, and the shortest allowed; both feature sets and several windows.
import { afterAll, describe, expect, it } from 'vitest'
import { bitExact, hashOf } from '../../testing/pins.ts'
import { key, normal } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type FeatureVector, featureMatrix, permutationEntropy, timeSeriesFeatures } from './index.ts'

// Retaken after the pairwise order of the tensor sums (TB-22, docs/perf/pairwise-summation.md): the entropies average logs with the tensor sum.
// With the old kernels restored every pin taken from the code before the change passes, so only the last bits of the sums moved.
const PINS: Record<string, string> = {
  'noise/efficient': 'c0bb7fca39842bc8',
  'noise/all': '6932f82666ed21aa',
  'seasonal/efficient': 'eb4c853a43503f1a',
  'seasonal/all': 'da089ac5e53717c1',
  'grid/efficient': '2fb8974eb27ca50a',
  'grid/all': '7d393f23fd95fa77',
  'spiky/efficient': '8345b9ce823df354',
  'spiky/all': '90ecce84e73aae56',
  'seasonal/window12': '759a36f2931c796e',
  'noise/window3': '61c944e054885602',
  flat: '6e203a8d393b64a5',
  line: 'ecee1ab172597a8f',
  short: '9763a93a3bb5305a',
  odd: '4dd14ac0614f5b36',
  matrix: 'd9b97cc6cf61e690',
  permutation: 'd69c1c9216280b9e',
  'permutation-gap': '66759a07bf5e56ab',
  'permutation-inf': 'a1fa6fc7a1ebc435',
}

const unset: string[] = []

/** Compare a hash with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, name).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

/** A feature vector as text: every name with its value, the sign of a zero and the non-finite numbers kept. */
function text(f: FeatureVector): string {
  return f.names.map((name, i) => `${name}=${Object.is(f.values[i], -0) ? '-0' : f.values[i]}`).join('\n')
}

const NOISE = Array.from(toFlat(normal(key(21), [600])))
const SEASONAL = NOISE.map((v, t) => 0.01 * t + Math.sin((2 * Math.PI * t) / 12) + 0.4 * v)
const GRID = NOISE.map((v) => Math.round(v * 2) / 2)
const SPIKY = NOISE.map((v, t) => (t % 37 === 0 ? 8 * v : v))

describe.skipIf(!bitExact)('timeSeriesFeatures, bit for bit', () => {
  it('noise, a seasonal series, a grid, a series with outliers: both sets', () => {
    for (const [name, x] of [
      ['noise', NOISE.slice(0, 300)],
      ['seasonal', SEASONAL.slice(0, 300)],
      ['grid', GRID.slice(0, 300)],
      ['spiky', SPIKY.slice(0, 300)],
    ] as const) {
      pin(`${name}/efficient`, hashOf(text(timeSeriesFeatures(x))))
      pin(`${name}/all`, hashOf(text(timeSeriesFeatures(x, { set: 'all' }))))
    }
    pin('seasonal/window12', hashOf(text(timeSeriesFeatures(SEASONAL, { window: 12 }))))
    pin('noise/window3', hashOf(text(timeSeriesFeatures(NOISE.slice(0, 100), { window: 3 }))))
  })

  it('a flat series, a straight line, the shortest series and an odd length', () => {
    pin('flat', hashOf(text(timeSeriesFeatures(Array.from({ length: 40 }, () => 3)))))
    pin('line', hashOf(text(timeSeriesFeatures(Array.from({ length: 50 }, (_, t) => 2 * t - 7)))))
    pin('short', hashOf(text(timeSeriesFeatures(NOISE.slice(0, 16)))))
    pin('odd', hashOf(text(timeSeriesFeatures(SEASONAL.slice(0, 77)))))
    expect(() => timeSeriesFeatures(NOISE.slice(0, 15))).toThrow(/16/)
  })

  it('the feature matrix of several series, and the permutation entropy at several orders and delays', () => {
    const m = featureMatrix([NOISE.slice(0, 64), SEASONAL.slice(0, 64), GRID.slice(0, 64)])
    pin('matrix', hashOf(m.rows.map((row) => row.join(',')).join('\n')))
    const out: string[] = []
    for (const [name, x] of [
      ['noise', NOISE],
      ['grid', GRID],
      ['seasonal', SEASONAL],
    ] as const) {
      for (const order of [2, 3, 4, 5]) {
        for (const delay of [1, 2, 3]) {
          out.push(
            `${name} ${order} ${delay} ${permutationEntropy(x, order, delay)} ${permutationEntropy(x, order, delay, false)}`,
          )
        }
      }
    }
    pin('permutation', hashOf(out.join('\n')))
    const withGap = NOISE.slice(0, 60)
    withGap[30] = Number.NaN
    pin('permutation-gap', hashOf(`${permutationEntropy(withGap, 3)} ${permutationEntropy(withGap, 4, 2)}`))
    pin(
      'permutation-inf',
      hashOf(
        `${permutationEntropy([1, Number.POSITIVE_INFINITY, 2, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, 0, 5, -Number.POSITIVE_INFINITY], 3)}`,
      ),
    )
    expect(() => permutationEntropy(NOISE, 1)).toThrow(/order/)
    expect(() => permutationEntropy(NOISE.slice(0, 5), 4, 3)).toThrow(/short/)
  })
})
