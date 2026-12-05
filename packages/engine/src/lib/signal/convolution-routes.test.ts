// The convolutions and what is built on them: `convolve` and `correlate` (whose default stays the loop), the moving average, the matched
// filter, the lag of the cross-correlation and the continuous wavelet transform, which choose between the loop, the FFT and (the moving
// average) a running sum by the size of the problem. The direct route is checked against the definitions (a sum over the lags, a mean
// over the window, an impulse and its wavelet); the last block compares the routes: below the crossover they must be the loop's bits and
// above it the new default is the loop within the tolerance of an FFT.
import { describe, expect, it } from 'vitest'
import { grad, vmap } from '../autodiff/index.ts'
import { chooseConvolutionMethod, convolutionRange, convolve, correlate } from '../numerics/convolution/index.ts'
import { key, normal } from '../random/index.ts'
import { flip, fromStorage, mul, sum, toFlat, type Value } from '../tensor/index.ts'
import { cwt, matchedFilter, movingAverage } from './index.ts'
import { crossCorrelationLag } from './similarity.ts'

const noise = (seed: number, n: number): Value => normal(key(seed), [n])
const MODES = ['full', 'same', 'valid'] as const
/** The values of a result, the sign of every zero kept (an equality of these is an equality of the bits). */
const bits = (x: Value): number[] => Array.from(toFlat(x))

/** The full convolution of two rows as the definition says: y_k = sum_i a_i v_{k-i}. */
function fullConvolution(a: number[], v: number[]): number[] {
  const out: number[] = Array.from({ length: a.length + v.length - 1 }, () => 0)
  for (const [i, ai] of a.entries()) for (const [j, vj] of v.entries()) out[i + j] = (out[i + j] as number) + ai * vj
  return out
}

describe('the direct route is the definition', () => {
  it.each([
    [1, 1],
    [5, 3],
    [3, 5],
    [40, 7],
    [129, 129],
    [300, 64],
  ] as const)(
    'convolve and correlate, %i x %i: the full output is the sum over the lags, and the other modes are its slices',
    (n, m) => {
      const a = toFlat(noise(n, n))
      const v = toFlat(noise(m + 50, m))
      const want = fullConvolution(Array.from(a), Array.from(v))
      const got = Array.from(toFlat(convolve(noise(n, n), noise(m + 50, m), 'full', 'direct')))
      expect(got.length).toBe(want.length)
      for (const [k, w] of want.entries()) expect(got[k] as number).toBeCloseTo(w, 11)
      // Correlation is convolution with the reversed second row.
      const correlated = Array.from(toFlat(correlate(noise(n, n), noise(m + 50, m), 'full', 'direct')))
      const reversed = fullConvolution(Array.from(a), Array.from(toFlat(flip(noise(m + 50, m), 0))))
      for (const [k, w] of reversed.entries()) expect(correlated[k] as number).toBeCloseTo(w, 11)
      // The central part of the full output is the same mode (numpy's convention), and the valid part its core.
      const same = Array.from(toFlat(convolve(noise(n, n), noise(m + 50, m), 'same', 'direct')))
      const [from] = convolutionRange(n, m, 'same')
      expect(same.length).toBe(Math.max(n, m))
      for (const [k, s] of same.entries()) expect(s).toBe(got[(from as number) + k] as number)
    },
  )

  it.each([1, 2, 3, 7, 16, 31, 33, 64, 100, 500])(
    'movingAverage, window %i: the mean over each window, zeros outside the signal',
    (window) => {
      const x = noise(1, 1500)
      const xs = toFlat(x)
      const valid = toFlat(movingAverage(x, window, 'valid', 'direct'))
      expect(valid.length).toBe(1500 - window + 1)
      for (const i of [0, 1, 700, 1500 - window]) {
        let total = 0
        for (let j = 0; j < window; j++) total += xs[i + j] as number
        expect(valid[i] as number).toBeCloseTo(total / window, 12)
      }
      // The full output starts with partial windows over the zero padding.
      const full = toFlat(movingAverage(x, window, 'full', 'direct'))
      expect(full.length).toBe(1500 + window - 1)
      let head = 0
      for (let j = 0; j < Math.min(window, 3); j++) head += xs[j] as number
      expect(full[Math.min(window, 3) - 1] as number).toBeCloseTo(head / window, 12)
    },
  )

  it('movingAverage of a signal with a large offset is the offset plus the mean of the rest', () => {
    const rest = toFlat(noise(2, 700))
    const offset = fromStorage(
      Float64Array.from(rest, (v) => 1e6 + v),
      [700],
      'float64',
    )
    const got = toFlat(movingAverage(offset, 50, 'valid', 'direct'))
    for (const i of [0, 300, 650]) {
      let total = 0
      for (let j = 0; j < 50; j++) total += rest[i + j] as number
      expect(got[i] as number).toBeCloseTo(1e6 + total / 50, 8)
    }
  })

  it.each([
    ['short', 30],
    ['long', 150],
  ] as const)(
    'matchedFilter, a %s template: the correlation with the template at every offset, and it peaks where the template sits',
    (_name, m) => {
      const x = toFlat(noise(3, 800))
      const t = toFlat(noise(4, m))
      const valid = toFlat(matchedFilter(noise(3, 800), noise(4, m), 'valid', 'direct'))
      expect(valid.length).toBe(800 - m + 1)
      for (const k of [0, 123, 800 - m]) {
        let total = 0
        for (let j = 0; j < m; j++) total += (x[k + j] as number) * (t[j] as number)
        expect(valid[k] as number).toBeCloseTo(total, 10)
      }
      // A template buried in nothing is found at its own position.
      const buried = fromStorage(
        Float64Array.from({ length: 800 }, (_, i) => (i >= 217 && i < 217 + m ? (t[i - 217] as number) : 0)),
        [800],
        'float64',
      )
      const out = toFlat(matchedFilter(buried, noise(4, m), 'valid', 'direct'))
      expect(out.indexOf(Math.max(...out))).toBe(217)
    },
  )

  it.each([
    [40, 40, 3],
    [500, 500, 17],
    [2000, 2000, -40],
    [900, 300, 5],
    [300, 900, 5],
  ] as const)('crossCorrelationLag of shifted noise (%i and %i samples, shift %i) is the shift', (n, m, shift) => {
    const base = toFlat(noise(n + m, n + m + Math.abs(shift) + 60))
    const a = base.slice(60 + shift, 60 + shift + n)
    const b = base.slice(60, 60 + m)
    expect(crossCorrelationLag(a, b, 'direct')).toBe(0 - shift)
  })

  it.each(['mexh', 'morl', 'cmor1.5-1.0', 'gaus2'])(
    'cwt, %s: an impulse is answered by the wavelet centred on it, and a sine twice as slow peaks at a scale twice as large',
    (name) => {
      const n = 512
      const impulse = fromStorage(
        Float64Array.from({ length: n }, (_, i) => (i === 256 ? 1 : 0)),
        [n],
        'float64',
      )
      const r = cwt(impulse, [4, 16], name, 1, 'direct')
      const re = toFlat(r.coefficients.re)
      const im = toFlat(r.coefficients.im)
      for (const scale of [0, 1]) {
        let best = 0
        const size = (t: number): number => Math.hypot(re[scale * n + t] as number, im[scale * n + t] as number)
        for (let t = 1; t < n; t++) if (size(t) > size(best)) best = t
        expect(Math.abs(best - 256)).toBeLessThanOrEqual(4)
      }
      // Scale covariance: the scales are a geometric grid of ratio sqrt(2), so a period twice as long moves the peak two steps.
      const scales = [4, 5.657, 8, 11.314, 16, 22.627, 32, 45.255, 64, 90.51, 128]
      const peak = (period: number): number => {
        const sine = fromStorage(
          Float64Array.from({ length: 1024 }, (_, i) => Math.sin((2 * Math.PI * i) / period)),
          [1024],
          'float64',
        )
        const c = cwt(sine, scales, name, 1, 'direct').coefficients
        const cre = toFlat(c.re)
        const cim = toFlat(c.im)
        let best = 0
        let bestSize = -1
        for (const s of scales.keys()) {
          let total = 0
          for (let t = 384; t < 640; t++)
            total += Math.hypot(cre[s * 1024 + t] as number, cim[s * 1024 + t] as number) ** 2
          if (total > bestSize) {
            bestSize = total
            best = s
          }
        }
        return best
      }
      expect(Math.abs(peak(128) - peak(64) - 2)).toBeLessThanOrEqual(1)
    },
  )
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
          if (chooseConvolutionMethod(n, m, mode) === 'direct') expect(bits(auto), label).toEqual(bits(loop))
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
        expect(bits(movingAverage(x, window, mode)), `${window} ${mode}`).toEqual(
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
    expect(bits(movingAverage(fromStorage(gap, [700], 'float64'), 40))).toEqual(
      bits(movingAverage(fromStorage(gap, [700], 'float64'), 40, 'valid', 'direct')),
    )
    // A tracked signal takes the loop, so its gradient is the loop's.
    const g = grad((v: Value) => sum(movingAverage(v, 40)))(x as Value)
    const gDirect = grad((v: Value) => sum(movingAverage(v, 40, 'valid', 'direct')))(x as Value)
    expect(bits(g)).toEqual(bits(gDirect))
    expect(() => movingAverage([], 20)).toThrow(/non-empty/)
  })

  it('matchedFilter, crossCorrelationLag and cwt: the loop where kernels are short, the FFT within its rounding where long', () => {
    const x = noise(8, 2000)
    const long = noise(9, 300)
    for (const mode of MODES) {
      expect(relative(matchedFilter(x, long, mode), matchedFilter(x, long, mode, 'direct')), mode).toBeLessThan(1e-13)
      const short = noise(10, 20)
      expect(bits(matchedFilter(x, short, mode)), mode).toEqual(bits(matchedFilter(x, short, mode, 'direct')))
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
    expect(bits(small.coefficients.re)).toEqual(bits(cwt(signal, [1, 2, 3], 'mexh', 1, 'direct').coefficients.re))
  })
})
