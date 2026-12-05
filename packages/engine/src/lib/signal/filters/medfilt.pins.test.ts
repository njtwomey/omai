// The median filter pinned bit for bit: it sorted every window of the padded signal (one sort per sample); a signal that nothing is tracing
// is now filtered with a sorted window that takes one sample in and gives one out. Each pin is a hash of the filtered signal (dtype,
// shape and every value, with the sign of a zero and the non-finite numbers kept) for one signal and kernel size. The signals have ties
// (a coarse grid), zeros of both signs (which the stable sort keeps in order), infinities, a missing sample (the sort puts it last), and
// the sizes around the kernel (kernels longer than the signal, a signal of one sample); a single-precision signal, integers and
// two-dimensional arrays go the way they went, and so does the gradient.
import { afterAll, describe, expect, it } from 'vitest'
import { bitsPin, hashOf } from '../../../testing/pins.ts'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { fromStorage, mul, sum, toFlat, type Value } from '../../tensor/index.ts'
import { medfilt } from './index.ts'

const PINS: Record<string, string> = {
  'noise': 'b2445e9dcb254b3d',
  'grid': '14784249dd19039f',
  'zeros': '518dc1e0926c2fba',
  'spiky': '2263adb09e012acc',
  'infinity': 'd7c37df43b5161e0',
  'nan': '1ebcff80d267671c',
  'one': '2824bb34f23667f6',
  'two': '400f0e39a425fa23',
  'five': '34aa1471f0b824db',
  'constant': '8c23591b0a325485',
  'float32': 'a8be00386c8f45fc',
  'integers': '694a03da5aba0124',
  'list-kernel': '6f9de2b9da3cae6d',
  'matrix': '43413721c0731749',
  'matrix-kernels': '4542d2775be7a7df',
  'gradient': '45c884ac7bf42a0c',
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

const NOISE = Array.from(toFlat(normal(key(31), [300])))
const GRID = NOISE.map((v) => Math.round(v * 2) / 2)
const ZEROS = NOISE.map((v, i) => (i % 3 === 0 ? 0 : i % 3 === 1 ? -0 : Math.round(v)))
const SPIKY = NOISE.map((v, i) => (i % 17 === 0 ? 50 * v : v))
const WITH_INFINITY = NOISE.map((v, i) =>
  i % 23 === 0 ? Number.POSITIVE_INFINITY : i % 29 === 0 ? Number.NEGATIVE_INFINITY : v,
)
const WITH_NAN = NOISE.map((v, i) => (i % 41 === 0 ? Number.NaN : v))

const SIGNALS = {
  noise: NOISE,
  grid: GRID,
  zeros: ZEROS,
  spiky: SPIKY,
  infinity: WITH_INFINITY,
  nan: WITH_NAN,
  one: [4],
  two: [3, -1],
  five: NOISE.slice(0, 5),
  constant: NOISE.map(() => 2),
}

describe('medfilt, bit for bit', () => {
  for (const [name, x] of Object.entries(SIGNALS)) {
    it(`${name}: several kernel sizes`, () => {
      const out: string[] = []
      for (const k of [1, 3, 5, 7, 31, 101, 301, 401]) out.push(bitsPin([medfilt(x, k)]))
      pin(name, hashOf(out.join(',')))
    })
  }

  it('a single-precision signal, integers, a list kernel and two-dimensional arrays', () => {
    pin('float32', bitsPin([medfilt(fromStorage(Float32Array.from(NOISE), [300], 'float32'), 5)]))
    pin(
      'integers',
      bitsPin([
        medfilt(
          NOISE.map((v) => Math.round(3 * v)),
          7,
        ),
      ]),
    )
    pin('list-kernel', bitsPin([medfilt(NOISE, [9])]))
    pin('matrix', bitsPin([medfilt(fromStorage(Float64Array.from(NOISE.slice(0, 120)), [10, 12], 'float64'), 3)]))
    pin(
      'matrix-kernels',
      bitsPin([medfilt(fromStorage(Float64Array.from(NOISE.slice(0, 120)), [10, 12], 'float64'), [3, 5])]),
    )
    expect(() => medfilt(NOISE, 4)).toThrow(/odd/)
    expect(() => medfilt(NOISE, [3, 3])).toThrow(/one kernel size/)
  })

  it('the gradient of a function of the filtered signal', () => {
    const x = fromStorage(Float64Array.from(NOISE.slice(0, 40)), [40], 'float64')
    const loss = (v: Value): Value => {
      const m = medfilt(v, 5)
      return sum(mul(m, m))
    }
    pin('gradient', bitsPin([grad(loss)(x) as Value]))
  })
})
