// The ndimage-style correlations and the filters built on them, pinned bit for bit: they were sums of sliced and scaled copies of the
// border-extended input, and are now one pass over its storage when nothing is traced (a traced call still builds the sums, which
// is what the gradients differentiate). The pins were taken from the code before the change; the last block compares the plain
// pass with the traced one on the same inputs, entry for entry. Each pin is the hash of a group of results; a failure lists them.
import { afterAll, describe, expect, it } from 'vitest'
import { bitExact, bitsPin, hashOf } from '../../../testing/pins.ts'
import { jvp } from '../../autodiff/index.ts'
import type { BorderMode } from '../../numerics/convolution/index.ts'
import { key, uniform } from '../../random/index.ts'
import { fromStorage, primalOf, type Tensor, tensor, toFlat, type Value } from '../../tensor/index.ts'
import * as I from './index.ts'

const PINS: Record<string, string> = {
  'c1d/reflect': '4b94d5a683d918ba',
  'c1d/mirror': '302e6411a0102d4f',
  'c1d/nearest': 'b23840032969d6a1',
  'c1d/wrap': 'd5954886472c05e6',
  'c1d/constant': '1f4c9cc036ca071e',
  '1d-filters/reflect': 'a2c22822af0c5052',
  '1d-filters/mirror': '23b678245bdc3a62',
  '1d-filters/nearest': 'bd2dab45e6f855c7',
  '1d-filters/wrap': '88af2f991a8c893d',
  '1d-filters/constant': '83ed28369ba15b0e',
  'cnd/reflect': '658587ba92b8587e',
  'cnd/mirror': '4a1b57f81f7ee854',
  'cnd/nearest': 'd1d8ef68a82751ca',
  'cnd/wrap': 'eab5fa6a4c791592',
  'cnd/constant': '81d8ff3f3b1d3bff',
  'filters/reflect': '47b9b46a2c39f7be',
  'filters/mirror': 'c222d9c7cdd2cdeb',
  'filters/nearest': '02df7acf7f7a322b',
  'filters/wrap': '23cad7dfb15f3d81',
  'filters/constant': 'ecd270b329971c7f',
  gabor: 'b5f9f14b004af9ab',
  special: '052f856f2ff19769',
  negzero: '8b58f3810b52a349',
  dtypes: '70b09800c771715e',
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

/** Values in steps of 1/16 from -1/2 to 1/2 (zeros, ties and both signs) in the given shape. */
function noise(seed: number, shape: readonly number[]): Tensor<'float64'> {
  const u = toFlat(uniform(key(seed), shape))
  return fromStorage(
    Float64Array.from(u, (v) => Math.round(v * 16) / 16 - 0.5),
    [...shape],
    'float64',
  )
}

const MODES: readonly BorderMode[] = ['reflect', 'mirror', 'nearest', 'wrap', 'constant']
const IMG = noise(1, [17, 23])
const VOL = noise(2, [6, 7, 5])
const VEC = noise(3, [31])

describe('one-dimensional correlation keeps its bits', () => {
  it('every border, axis, length and origin', () => {
    for (const mode of MODES)
      pins(`c1d/${mode}`, (add) => {
        for (const k of [1, 2, 3, 4, 5, 8]) {
          const w = noise(10 + k, [k])
          for (const origin of new Set([0, -Math.floor(k / 2), Math.floor((k - 1) / 2)])) {
            const options = { mode, cval: 0.25, origin }
            add(`img0/${k}/${origin}`, I.correlate1d(IMG, w, 0, options))
            add(`img1/${k}/${origin}`, I.correlate1d(IMG, w, 1, options))
          }
          add(`vol1/${k}`, I.correlate1d(VOL, w, 1, { mode }))
          add(`vol0/${k}`, I.correlate1d(VOL, w, 0, { mode }))
          add(`vec/${k}`, I.correlate1d(VEC, w, -1, { mode }))
          add(`conv/${k}`, I.convolve1d(IMG, w, 1, { mode }))
        }
      })
  })

  it('the 1-D Gaussian, uniform and derivative filters', () => {
    for (const mode of MODES)
      pins(`1d-filters/${mode}`, (add) => {
        add('gauss', I.gaussianFilter1d(IMG, 1.5, 1, { mode }))
        add('gauss-d1', I.gaussianFilter1d(IMG, 1.2, 0, { mode, order: 1 }))
        add('uniform', I.uniformFilter1d(IMG, 4, 0, { mode }))
      })
  })
})

describe.skipIf(!bitExact)('multidimensional correlation keeps its bits', () => {
  it('kernels of several shapes, origins and borders', () => {
    for (const mode of MODES)
      pins(`cnd/${mode}`, (add) => {
        for (const shape of [
          [3, 3],
          [2, 4],
          [5, 1],
          [1, 6],
          [4, 4],
        ]) {
          const w = noise(30 + (shape[0] ?? 0) * 7 + (shape[1] ?? 0), shape)
          add(`img/${shape.join('x')}`, I.correlateNd(IMG, w, { mode, cval: -0.125 }))
          add(`conv/${shape.join('x')}`, I.convolveNd(IMG, w, { mode }))
        }
        add('img/origin', I.correlateNd(IMG, noise(40, [3, 5]), { mode, origin: [-1, 2] }))
        add('vol/3x3x1', I.correlateNd(VOL, noise(41, [3, 3, 1]), { mode }))
        add('vol/2x3x2', I.correlateNd(VOL, noise(42, [2, 3, 2]), { mode, origin: 0 }))
        add('vec', I.correlateNd(VEC, noise(43, [5]), { mode }))
      })
  })

  it('the Gaussian, uniform, edge and Laplacian filters built on them', () => {
    for (const mode of MODES)
      pins(`filters/${mode}`, (add) => {
        add('gauss', I.gaussianFilter(IMG, [1.5, 0.8], { mode }))
        add('gauss/vol', I.gaussianFilter(VOL, 1, { mode, truncate: 2 }))
        add('gauss-d', I.gaussianFilter(IMG, 1.1, { mode, order: [1, 0] }))
        add('log', I.gaussianLaplace(IMG, 1.3, { mode }))
        add('ggm', I.gaussianGradientMagnitude(IMG, 1.3, { mode }))
        add('uniform', I.uniformFilter(IMG, [3, 5], { mode }))
        add('sobel', I.sobel(IMG, { mode }))
        add('sobel-h', I.sobel(IMG, { mode, axis: 1 }))
        add('scharr', I.scharr(IMG, { mode }))
        add('prewitt', I.prewitt(IMG, { mode }))
        add('laplace', I.laplace(IMG, { mode }))
      })
  })

  it('Gabor responses', () => {
    pins('gabor', (add) => {
      add('0', I.gabor(IMG, 0.3).real, I.gabor(IMG, 0.3).imag)
      add('theta', I.gabor(IMG, 0.2, { theta: 0.7, mode: 'nearest' }).real)
      add('bank', I.gaborBank(IMG, [0.2, 0.4], [0, 1]))
    })
  })
})

describe('correlation of what is not a plain float64 array', () => {
  const special = (v: number, i: number): number =>
    i % 29 === 7 ? Number.NaN : i % 31 === 3 ? Number.POSITIVE_INFINITY : v
  const nan = fromStorage(Float64Array.from(toFlat(IMG), special), [17, 23], 'float64')
  const w = tensor([0.5, 0, -1, 0.25])

  it('NaN and infinities spread under zero weights as they did', () => {
    pins('special', (add) => {
      add('c1d', I.correlate1d(nan, w, 1))
      add(
        'cnd',
        I.correlateNd(
          nan,
          tensor([
            [0, 1, 0],
            [1, -4, 1],
          ]),
        ),
      )
      add('gauss', I.gaussianFilter(nan, 1))
    })
  })

  it('negative zeros keep their sign', () => {
    const zeros = fromStorage(
      Float64Array.from(toFlat(IMG), (v, i) => (i % 3 === 0 ? -0 : v * 0)),
      [17, 23],
      'float64',
    )
    pins('negzero', (add) => {
      add('c1d', I.correlate1d(zeros, [0.5, 0.25, -1], 1))
      add(
        'cnd',
        I.correlateNd(zeros, [
          [1, -1],
          [0, 2],
        ]),
      )
    })
  })

  it('single-precision, integer and empty inputs', () => {
    const f32 = tensor(toFlat(IMG), { dtype: 'float32' })
    pins('dtypes', (add) => {
      add('f32', I.correlate1d(f32, [0.5, 0.25, -1]))
      add('f32/inexact', I.correlate1d(f32, [0.1, 0.3, -0.7]))
      add('f32/f32', I.correlate1d(f32, tensor([0.5, 0.25, -1], { dtype: 'float32' })))
      add(
        'int',
        I.correlate1d(
          tensor(
            [
              [1, 2, 3, 4],
              [5, 6, 7, 9],
            ],
            { dtype: 'int32' },
          ),
          [1, 0, -1],
        ),
      )
      add('empty/1d', I.correlate1d(tensor([[], []]), [1]))
      add('empty/nd', I.correlateNd(tensor([[], []]), [[1]]))
      add('one-tap', I.correlateNd(IMG, [[2]]))
    })
  })

  it('rejects what it rejected', () => {
    expect(() => I.correlate1d(IMG, [1, 2, 3], 0, { origin: 2 })).toThrow()
    expect(() => I.correlate1d(IMG, [[1, 2]], 0)).toThrow()
    expect(() => I.correlateNd(IMG, [1, 2, 3])).toThrow()
    expect(() => I.correlate1d(IMG, [1], 2)).toThrow()
  })
})

describe('the plain pass and the traced pass agree entry for entry', () => {
  const same = (a: Value, b: Value): void => {
    const x = toFlat(a)
    const y = toFlat(b)
    expect(x.length).toBe(y.length)
    for (let i = 0; i < x.length; i++) expect(Object.is(x[i], y[i]), `entry ${i}: ${x[i]} against ${y[i]}`).toBe(true)
  }
  const traced = (f: (x: Value) => Value, x: Tensor<'float64'>): Value => primalOf(jvp(f, x as Value, x as Value).out)

  it('one-dimensional, multidimensional and composite filters over every border', () => {
    for (const mode of MODES) {
      const k = noise(50, [5])
      const w2 = noise(51, [3, 4])
      for (const f of [
        (x: Value): Value => I.correlate1d(x, k, 1, { mode, origin: -1 }),
        (x: Value): Value => I.correlate1d(x, k, 0, { mode }),
        (x: Value): Value => I.correlateNd(x, w2, { mode, cval: 0.5 }),
        (x: Value): Value => I.convolveNd(x, w2, { mode }),
        (x: Value): Value => I.gaussianFilter(x, [1.2, 2], { mode }),
        (x: Value): Value => I.sobel(x, { mode }),
      ])
        same(f(IMG), traced(f, IMG))
    }
  })

  it('with the weights traced as well', () => {
    const w = noise(52, [4])
    const out = jvp((p: { x: Value; w: Value }) => I.correlate1d(p.x, p.w, 1), { x: IMG, w }, { x: IMG, w }).out
    same(I.correlate1d(IMG, w, 1), primalOf(out))
  })
})
