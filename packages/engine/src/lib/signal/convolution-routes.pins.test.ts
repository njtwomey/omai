// The convolutions and what is built on them, pinned bit for bit on their direct route: `convolve` and `correlate` (whose default stays the
// loop), the moving average, the matched filter, the lag of the cross-correlation and the continuous wavelet transform, which now choose
// between the loop, the FFT and (the moving average) a running sum by the size of the problem. Each pin is the hash of a group of
// results taken from the code before the change; a failure lists them. The last block compares the routes that the sizes below the
// crossover keep (they must be the loop's bits) and, above it, the new default with the loop within the tolerance of an FFT.
import { afterAll, describe, expect, it } from 'vitest'
import { bitExact, bitsPin, hashOf } from '../../testing/pins.ts'
import { grad, vmap } from '../autodiff/index.ts'
import { chooseConvolutionMethod, convolutionRange, convolve, correlate } from '../numerics/convolution/index.ts'
import { key, normal } from '../random/index.ts'
import { fromStorage, mul, sum, toFlat, type Value } from '../tensor/index.ts'
import { cwt, matchedFilter, movingAverage } from './index.ts'
import { crossCorrelationLag } from './similarity.ts'

const PINS: Record<string, string> = {
  'convolve/1x1': '91b464d34b64e09f',
  'convolve/5x3': '710dcc32b7b9adbc',
  'convolve/3x5': '0f639f1dfc5d43af',
  'convolve/40x7': 'cabb920e60fcdbee',
  'convolve/129x129': '01441c26ea2cac2c',
  'convolve/300x64': 'dc397a8b2e7e33b3',
  'convolve/1000x200': '69d59f367f685808',
  'movingAverage/1': 'a8169721124f10ff',
  'movingAverage/2': 'bb9e061a0e0f8ef8',
  'movingAverage/3': '64cd63765d3a3d2a',
  'movingAverage/7': '38e6709dd807c6d5',
  'movingAverage/16': 'a3f32a483759ecc2',
  'movingAverage/31': '603f917f04f214b3',
  'movingAverage/33': '0f5ff82f52b045cb',
  'movingAverage/64': '6afa1e55a658aa97',
  'movingAverage/100': '3f393c80785b9072',
  'movingAverage/500': '959c1b3fa88cba7b',
  'movingAverage/offset': 'c9248cee72c2ee86',
  'matchedFilter/short': '7f67d2493c4b83d7',
  'matchedFilter/long': '35848878c4142e38',
  crossCorrelationLag: 'cfd5392070da054c',
  'cwt/mexh': 'c482b19a1ff290f2',
  'cwt/morl': 'fb9fdd845618cc44',
  'cwt/cmor1.5-1.0': 'e006a01cd606e11c',
  'cwt/gaus2': 'ed806136e771658a',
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

const noise = (seed: number, n: number): Value => normal(key(seed), [n])
const MODES = ['full', 'same', 'valid'] as const
const bits = (...xs: Value[]): string => bitsPin(xs)

describe.skipIf(!bitExact)('convolve and correlate, the direct route, before the speed fix', () => {
  const SIZES: readonly [number, number][] = [
    [1, 1],
    [5, 3],
    [3, 5],
    [40, 7],
    [129, 129],
    [300, 64],
    [1000, 200],
  ]
  it('every size and mode', () => {
    for (const [n, m] of SIZES) {
      const group: string[] = []
      for (const mode of MODES) {
        group.push(bits(convolve(noise(n, n), noise(m + 50, m), mode)))
        group.push(bits(correlate(noise(n, n), noise(m + 50, m), mode)))
      }
      pin(`convolve/${n}x${m}`, hashOf(group.join('\n')))
    }
  })
})

describe.skipIf(!bitExact)('the callers, the direct route, before the speed fix', () => {
  it('movingAverage: windows from 1 to 500, every mode, a signal with a large offset', () => {
    const x = noise(1, 1500)
    const offset = toFlat(noise(2, 700)).map((v) => 1e6 + v)
    for (const window of [1, 2, 3, 7, 16, 31, 33, 64, 100, 500]) {
      const group = MODES.map((mode) => bits(movingAverage(x, window, mode, 'direct')))
      pin(`movingAverage/${window}`, hashOf(group.join('\n')))
    }
    pin('movingAverage/offset', hashOf(MODES.map((mode) => bits(movingAverage(offset, 50, mode, 'direct'))).join('\n')))
  })

  it('matchedFilter: a short and a long template, every mode', () => {
    for (const [name, m] of [
      ['short', 30],
      ['long', 150],
    ] as const) {
      const group = MODES.map((mode) => bits(matchedFilter(noise(3, 800), noise(4, m), mode, 'direct')))
      pin(`matchedFilter/${name}`, hashOf(group.join('\n')))
    }
  })

  it('crossCorrelationLag: shifted noise, equal and different lengths', () => {
    const lags: number[] = []
    for (const [n, m, shift] of [
      [40, 40, 3],
      [500, 500, 17],
      [2000, 2000, -40],
      [900, 300, 5],
      [300, 900, 5],
    ] as const) {
      const base = toFlat(noise(n + m, n + m + shift + 60))
      const a = base.slice(60 + shift, 60 + shift + n)
      const b = base.slice(60, 60 + m)
      lags.push(crossCorrelationLag(a, b, 'direct'))
    }
    pin('crossCorrelationLag', hashOf(lags.join(',')))
  })

  it('cwt: three wavelets, scales from 1 to 64', () => {
    for (const name of ['mexh', 'morl', 'cmor1.5-1.0', 'gaus2']) {
      const r = cwt(noise(5, 512), [1, 2, 3, 4.5, 8, 16, 32, 64], name, 1, 'direct')
      pin(`cwt/${name}`, bits(r.coefficients.re, r.coefficients.im))
    }
  })
})

/** The largest difference of two results over the largest value of the second. */
function relative(a: Value, b: Value): number {
  const x = toFlat(a)
  const y = toFlat(b)
  expect(x.length).toBe(y.length)
  let diff = 0
  let size = 0
  for (let i = 0; i < y.length; i++) {
    diff = Math.max(diff, Math.abs((x[i] ?? 0) - (y[i] ?? 0)))
    size = Math.max(size, Math.abs(y[i] ?? 0))
  }
  return size === 0 ? diff : diff / size
}

describe('the new routes against the loop', () => {
  it('chooseConvolutionMethod keeps the loop for short kernels and small products and takes the FFT above about 100 taps', () => {
    expect(chooseConvolutionMethod(10000, 20)).toBe('direct')
    expect(chooseConvolutionMethod(10000, 60)).toBe('direct')
    expect(chooseConvolutionMethod(10000, 500)).toBe('fft')
    expect(chooseConvolutionMethod(40, 7)).toBe('direct')
    expect(chooseConvolutionMethod(129, 129)).toBe('direct')
    expect(chooseConvolutionMethod(256, 256)).toBe('fft')
    expect(chooseConvolutionMethod(5, 3, 'same')).toBe('direct')
    // The loop only computes the outputs the mode keeps: a valid output of a long kernel is short.
    expect(chooseConvolutionMethod(2000, 1900, 'valid')).toBe('direct')
    expect(chooseConvolutionMethod(2000, 1900, 'full')).toBe('fft')
    expect(convolutionRange(5, 3, 'same')).toEqual([1, 6])
  })

  it("'auto' is the loop's bits below the crossover and within the FFT's rounding above it, in every mode and both orders", () => {
    for (const [n, m] of [
      [40, 7],
      [129, 129],
      [300, 64],
      [1000, 200],
      [200, 1000],
      [2048, 600],
    ] as const) {
      const a = noise(n, n)
      const v = noise(m + 50, m)
      for (const mode of MODES) {
        for (const f of [convolve, correlate]) {
          const loop = f(a, v, mode, 'direct')
          const auto = f(a, v, mode, 'auto')
          const label = `${f.name} ${n}x${m} ${mode}`
          if (chooseConvolutionMethod(n, m, mode) === 'direct') expect(bits(auto), label).toBe(bits(loop))
          else expect(relative(auto, loop), label).toBeLessThan(1e-13)
          expect(relative(f(a, v, mode, 'fft'), loop), `${label} fft`).toBeLessThan(1e-13)
        }
      }
    }
  })

  it("the FFT route keeps the dtype, and gives the loop's gradients and batches", () => {
    const single = fromStorage(Float32Array.from(toFlat(noise(1, 300))), [300], 'float32')
    const kernel = fromStorage(Float32Array.from(toFlat(noise(2, 120))), [120], 'float32')
    expect(convolve(single, kernel, 'full', 'fft').dtype).toBe('float32')
    expect(relative(convolve(single, kernel, 'full', 'fft'), convolve(single, kernel, 'full', 'direct'))).toBeLessThan(
      1e-6,
    )
    const x = noise(3, 400)
    const k = noise(4, 150)
    const loss =
      (method: 'direct' | 'fft') =>
      ([p, q]: [Value, Value]): Value => {
        const y = convolve(p, q, 'same', method)
        return sum(mul(y, y))
      }
    const gLoop = grad(loss('direct'))([x as Value, k as Value])
    const gFft = grad(loss('fft'))([x as Value, k as Value])
    expect(relative(gFft[0] as Value, gLoop[0] as Value)).toBeLessThan(1e-12)
    expect(relative(gFft[1] as Value, gLoop[1] as Value)).toBeLessThan(1e-12)
    const rows = fromStorage(Float64Array.from(toFlat(noise(5, 3 * 200))), [3, 200], 'float64')
    const batched = vmap((row: Value) => convolve(row, k, 'full', 'fft'))(rows)
    expect(batched.shape).toEqual([3, 349])
    expect(relative(batched, vmap((row: Value) => convolve(row, k, 'full', 'direct'))(rows))).toBeLessThan(1e-13)
  })

  it('movingAverage: the loop below 16 taps, the running sum above within 1e-14, the loop for tracked or non-finite signals', () => {
    const x = noise(6, 700)
    for (const window of [1, 5, 15]) {
      for (const mode of MODES)
        expect(bits(movingAverage(x, window, mode)), `${window} ${mode}`).toBe(
          bits(movingAverage(x, window, mode, 'direct')),
        )
    }
    const offset = fromStorage(
      Float64Array.from(toFlat(noise(7, 900)), (v) => 1e6 + v),
      [900],
      'float64',
    )
    for (const window of [16, 17, 64, 100, 700, 701, 900, 1500]) {
      for (const mode of MODES) {
        const label = `${window} ${mode}`
        expect(relative(movingAverage(x, window, mode), movingAverage(x, window, mode, 'direct')), label).toBeLessThan(
          1e-14,
        )
        expect(
          relative(movingAverage(offset, window, mode), movingAverage(offset, window, mode, 'direct')),
          `offset ${label}`,
        ).toBeLessThan(1e-14)
      }
    }
    // A missing sample stays in the windows that hold it and nowhere else.
    const gap = Float64Array.from(toFlat(x))
    gap[300] = Number.NaN
    const withGap = toFlat(movingAverage(fromStorage(gap, [700], 'float64'), 40))
    expect(withGap.filter(Number.isNaN)).toHaveLength(40)
    expect(bits(movingAverage(fromStorage(gap, [700], 'float64'), 40))).toBe(
      bits(movingAverage(fromStorage(gap, [700], 'float64'), 40, 'valid', 'direct')),
    )
    // A tracked signal takes the loop, so its gradient is the loop's.
    const g = grad((v: Value) => sum(movingAverage(v, 40)))(x as Value)
    const gDirect = grad((v: Value) => sum(movingAverage(v, 40, 'valid', 'direct')))(x as Value)
    expect(bits(g)).toBe(bits(gDirect))
    expect(() => movingAverage([], 20)).toThrow(/non-empty/)
  })

  it('matchedFilter, crossCorrelationLag and cwt: the loop where kernels are short, the FFT within its rounding where long', () => {
    const x = noise(8, 2000)
    const long = noise(9, 300)
    for (const mode of MODES) {
      expect(relative(matchedFilter(x, long, mode), matchedFilter(x, long, mode, 'direct')), mode).toBeLessThan(1e-13)
      const short = noise(10, 20)
      expect(bits(matchedFilter(x, short, mode)), mode).toBe(bits(matchedFilter(x, short, mode, 'direct')))
    }
    const base = toFlat(noise(11, 5000))
    for (const [shift, n] of [
      [7, 3000],
      [-250, 4000],
      [0, 2500],
    ] as const) {
      const a = base.slice(300 + shift, 300 + shift + n)
      const b = base.slice(300, 300 + n)
      expect(crossCorrelationLag(a, b), `shift ${shift}`).toBe(crossCorrelationLag(a, b, 'direct'))
      expect(crossCorrelationLag(a, b, 'fft')).toBe(0 - shift)
    }
    const signal = noise(12, 512)
    const scales = [1, 2, 3, 6, 12, 24, 48]
    for (const name of ['mexh', 'morl', 'cmor1.5-1.0']) {
      const auto = cwt(signal, scales, name)
      const loop = cwt(signal, scales, name, 1, 'direct')
      expect(relative(auto.coefficients.re, loop.coefficients.re), name).toBeLessThan(1e-11)
      expect(relative(auto.coefficients.im, loop.coefficients.im), name).toBeLessThan(1e-11)
    }
    // The scales whose kernels are short are the loop's, to the bit.
    const small = cwt(signal, [1, 2, 3], 'mexh')
    expect(bits(small.coefficients.re)).toBe(bits(cwt(signal, [1, 2, 3], 'mexh', 1, 'direct').coefficients.re))
  })
})
