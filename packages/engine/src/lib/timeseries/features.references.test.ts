// The series features against their definitions, each written out here from the series (the moments, quantiles, autocorrelations, crossings,
// strikes, peaks, block statistics, trend, tsfresh-style sums, a naive discrete Fourier transform for the spectral shape, and ordinal
// patterns for the permutation entropy); the entropies and fractal exponents are the library's own estimators of the z-scored or raw series,
// which have references of their own. The feature vector must have exactly these names and values, and the matrix the same rows.
import { describe, expect, it } from 'vitest'
import { approximateEntropy, sampleEntropy } from '../information/index.ts'
import { key, normal } from '../random/index.ts'
import { detrendedFluctuation, hurstRs } from '../stochastic/index.ts'
import { toFlat } from '../tensor/index.ts'
import { featureMatrix, permutationEntropy, timeSeriesFeatures } from './index.ts'

const NOISE = Array.from(toFlat(normal(key(21), [600])))
const SEASONAL = NOISE.map((v, t) => 0.01 * t + Math.sin((2 * Math.PI * t) / 12) + 0.4 * v)
const GRID = NOISE.map((v) => Math.round(v * 2) / 2)
const SPIKY = NOISE.map((v, t) => (t % 37 === 0 ? 8 * v : v))

const sum = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0)
const mean = (xs: readonly number[]): number => sum(xs) / xs.length
const variance = (xs: readonly number[]): number => {
  const m = mean(xs)
  return sum(xs.map((v) => (v - m) ** 2)) / xs.length
}
/** numpy's default quantile: linear interpolation between the order statistics at q (n - 1). */
function quantile(sorted: readonly number[], q: number): number {
  const pos = q * (sorted.length - 1)
  const lo = Math.floor(pos)
  const a = sorted[lo] as number
  const b = sorted[Math.min(lo + 1, sorted.length - 1)] as number
  return a + (pos - lo) * (b - a)
}

/** The ordinal pattern entropy by definition: windows of `order` values `delay` apart, each a permutation (ties by position). */
function permutationRef(x: readonly number[], order: number, delay: number, normalise = true): number {
  const n = x.length - (order - 1) * delay
  const counts = new Map<string, number>()
  for (let i = 0; i < n; i++) {
    const idx = Array.from({ length: order }, (_, k) => k)
    idx.sort((a, b) => {
      const va = x[i + a * delay] as number
      const vb = x[i + b * delay] as number
      return va < vb ? -1 : va > vb ? 1 : a - b
    })
    const pattern = idx.join(',')
    counts.set(pattern, (counts.get(pattern) ?? 0) + 1)
  }
  let h = 0
  for (const c of counts.values()) h -= (c / n) * Math.log(c / n)
  let factorial = 1
  for (let k = 2; k <= order; k++) factorial *= k
  return normalise ? h / Math.log(factorial) : h
}

/** The one-sided power spectrum of a series (constant removed, 'spectrum' scaling) from a direct transform: frequencies k / n. */
function spectrum(z: readonly number[]): { freq: number[]; power: number[] } {
  const n = z.length
  const m = mean(z)
  const x = z.map((v) => v - m)
  const bins = Math.floor(n / 2)
  const freq: number[] = []
  const power: number[] = []
  for (let k = 0; k <= bins; k++) {
    let re = 0
    let im = 0
    for (let t = 0; t < n; t++) {
      re += (x[t] as number) * Math.cos((2 * Math.PI * k * t) / n)
      im -= (x[t] as number) * Math.sin((2 * Math.PI * k * t) / n)
    }
    const doubled = k > 0 && !(n % 2 === 0 && k === bins)
    freq.push(k / n)
    power.push(((re * re + im * im) / (n * n)) * (doubled ? 2 : 1))
  }
  return { freq, power }
}

function longest(flags: readonly boolean[], want: boolean): number {
  let best = 0
  let run = 0
  for (const f of flags) {
    run = f === want ? run + 1 : 0
    best = Math.max(best, run)
  }
  return best
}

/** Every feature from its definition. */
function reference(
  x: readonly number[],
  options: { window?: number; set?: 'efficient' | 'all' } = {},
): Record<string, number> {
  const n = x.length
  const mu = mean(x)
  const v = variance(x)
  const sd = Math.sqrt(v)
  const z = sd > 0 ? x.map((u) => (u - mu) / sd) : x.map(() => 0)
  const sorted = [...x].sort((a, b) => a - b)
  const f: Record<string, number> = {}
  f['mean'] = mu
  f['std'] = sd
  f['min'] = sorted[0] as number
  f['max'] = sorted[n - 1] as number
  f['median'] = quantile(sorted, 0.5)
  f['iqr'] = quantile(sorted, 0.75) - quantile(sorted, 0.25)
  f['skewness'] = sd > 0 ? sum(z.map((u) => u ** 3)) / n : 0
  f['kurtosis'] = sd > 0 ? sum(z.map((u) => u ** 4)) / n - 3 : 0
  f['ratio_beyond_1_sigma'] = x.filter((u) => Math.abs(u - mu) > sd).length / n
  // The biased sample autocorrelation about the mean.
  const lags = Math.min(n - 1, Math.max(10, Math.floor(n / 4)))
  const c0 = sum(x.map((u) => (u - mu) ** 2)) / n
  const r = Array.from(
    { length: lags + 1 },
    (_, k) => sum(x.slice(0, n - k).map((u, t) => (u - mu) * ((x[t + k] as number) - mu))) / n / c0,
  )
  f['acf_lag1'] = r[1] as number
  f['acf_lag2'] = r[2] as number
  f['acf_first_e_crossing'] =
    Array.from({ length: lags }, (_, i) => i + 1).find((k) => (r[k] as number) < Math.exp(-1)) ?? lags
  f['acf_first_min'] =
    Array.from({ length: lags - 1 }, (_, i) => i + 1).find(
      (k) => (r[k] as number) < (r[k - 1] as number) && (r[k] as number) <= (r[k + 1] as number),
    ) ?? lags
  f['acf_sumsq_10'] = sum(r.slice(1, 11).map((u) => u * u))
  f['sample_entropy'] = sd > 0 ? sampleEntropy(z) : 0
  f['approximate_entropy'] = sd > 0 ? approximateEntropy(z) : 0
  f['permutation_entropy'] = permutationRef(x, 3, 1)
  // Spectral shape of the standardised series, without the zero frequency.
  const s = spectrum(z)
  const power = s.power.slice(1)
  const freq = s.freq.slice(1)
  const total = sum(power) || 1
  f['dominant_frequency'] = freq[power.indexOf(Math.max(...power))] ?? 0
  f['spectral_centroid'] = sum(freq.map((q, k) => q * (power[k] as number))) / total
  f['spectral_low_power_ratio'] = sum(power.slice(0, Math.max(1, Math.floor(power.length / 5)))) / total
  f['spectral_entropy'] =
    sum(power.map((p) => (p > 0 ? -(p / total) * Math.log(p / total) : 0))) / Math.log(power.length)
  // Trend and block statistics.
  const t = x.map((_, i) => i - (n - 1) / 2)
  const stt = sum(t.map((u) => u * u))
  const slope = sum(t.map((u, i) => u * ((x[i] as number) - mu))) / stt
  f['trend_slope'] = slope
  f['trend_r2'] = v > 0 ? (slope * slope * stt) / (n * v) : 0
  const w = Math.max(2, Math.min(options.window ?? 10, Math.floor(n / 2)))
  const blocks = Array.from({ length: Math.floor(n / w) }, (_, b) => x.slice(b * w, (b + 1) * w))
  const means = blocks.map(mean)
  const vars = blocks.map(variance)
  f['stability'] = variance(means)
  f['lumpiness'] = variance(vars)
  f['max_level_shift'] = Math.max(0, ...means.slice(1).map((m, k) => Math.abs(m - (means[k] as number))))
  f['max_variance_shift'] = Math.max(0, ...vars.slice(1).map((m, k) => Math.abs(m - (vars[k] as number))))
  // Crossings, peaks and strikes.
  const above = x.map((u) => u > mu)
  f['mean_crossings'] = above.slice(1).filter((a, k) => a !== above[k]).length / (n - 1)
  f['longest_strike_above_mean'] = longest(above, true)
  f['longest_strike_below_mean'] = longest(above, false)
  f['number_peaks'] = x.slice(1, -1).filter((u, k) => u > (x[k] as number) && u > (x[k + 2] as number)).length
  f['count_above_mean'] = above.filter(Boolean).length / n
  f['first_location_of_max'] = x.indexOf(f['max'] as number) / n
  f['last_location_of_min'] = (x.lastIndexOf(f['min'] as number) + 1) / n
  // The tsfresh-style sums.
  const d = x.slice(1).map((u, k) => u - (x[k] as number))
  f['mean_change'] = ((x[n - 1] as number) - (x[0] as number)) / (n - 1)
  f['mean_abs_change'] = sum(d.map(Math.abs)) / (n - 1)
  f['absolute_energy'] = sum(x.map((u) => u * u))
  f['cid_ce'] = Math.sqrt(sum(d.map((u) => u * u)))
  f['c3_lag1'] =
    sum(Array.from({ length: n - 2 }, (_, k) => (x[k] as number) * (x[k + 1] as number) * (x[k + 2] as number))) /
    (n - 2)
  f['time_reversal_asymmetry_lag1'] =
    sum(
      Array.from(
        { length: n - 2 },
        (_, k) => (x[k + 2] as number) ** 2 * (x[k + 1] as number) - (x[k + 1] as number) * (x[k] as number) ** 2,
      ),
    ) /
    (n - 2)
  f['fraction_unique'] = new Set(x).size / n
  if (options.set === 'all') {
    f['hurst_rs'] = hurstRs(x)
    f['dfa_exponent'] = detrendedFluctuation(x)
  }
  return f
}

function expectFeatures(
  x: readonly number[],
  options: { window?: number; set?: 'efficient' | 'all' },
  label: string,
): void {
  const got = timeSeriesFeatures(x, options)
  const want = reference(x, options)
  expect([...got.names].sort(), label).toEqual(Object.keys(want).sort())
  expect(got.values.length).toBe(got.names.length)
  for (const [name, v] of Object.entries(want)) {
    const g = got.byName[name] as number
    if (Number.isNaN(v)) expect(g, `${label} ${name}`).toBeNaN()
    else if (!Number.isFinite(v)) expect(g, `${label} ${name}`).toBe(v)
    else
      expect(Math.abs(g - v), `${label} ${name}: ${g} against ${v}`).toBeLessThanOrEqual(
        1e-9 * Math.max(1, Math.abs(v)),
      )
  }
}

describe('timeSeriesFeatures are their definitions', () => {
  it('noise, a seasonal series, a grid, a series with outliers: both sets', () => {
    for (const [name, x] of [
      ['noise', NOISE.slice(0, 300)],
      ['seasonal', SEASONAL.slice(0, 300)],
      ['grid', GRID.slice(0, 300)],
      ['spiky', SPIKY.slice(0, 300)],
    ] as const) {
      expectFeatures(x, {}, `${name}/efficient`)
      expectFeatures(x, { set: 'all' }, `${name}/all`)
    }
  })

  it('a window of the stability measures, of 12 and of 3', () => {
    expectFeatures(SEASONAL.slice(0, 300), { window: 12 }, 'seasonal/window12')
    expectFeatures(NOISE.slice(0, 100), { window: 3 }, 'noise/window3')
  })

  it('a flat series, a straight line, the shortest series and an odd length', () => {
    expectFeatures(
      Array.from({ length: 40 }, () => 3),
      {},
      'flat',
    )
    expectFeatures(
      Array.from({ length: 50 }, (_, t) => 2 * t - 7),
      {},
      'line',
    )
    expectFeatures(NOISE.slice(0, 16), {}, 'short')
    expectFeatures(SEASONAL.slice(0, 77), {}, 'odd')
    expect(() => timeSeriesFeatures(NOISE.slice(0, 15))).toThrow(/16/)
  })

  it('a straight line has its slope and r squared, a flat series is all zeros of spread, and a sine has its frequency', () => {
    const line = timeSeriesFeatures(Array.from({ length: 50 }, (_, t) => 2 * t - 7)).byName
    expect(line['trend_slope']).toBeCloseTo(2, 12)
    expect(line['trend_r2']).toBeCloseTo(1, 12)
    expect(line['mean_change']).toBeCloseTo(2, 12)
    const flat = timeSeriesFeatures(Array.from({ length: 40 }, () => 3)).byName
    for (const name of ['std', 'iqr', 'skewness', 'kurtosis', 'trend_slope', 'trend_r2', 'stability', 'sample_entropy'])
      expect(flat[name], name).toBe(0)
    expect(flat['fraction_unique']).toBe(1 / 40)
    const sine = Array.from({ length: 128 }, (_, t) => Math.sin((2 * Math.PI * t) / 16))
    expect(timeSeriesFeatures(sine).byName['dominant_frequency']).toBeCloseTo(1 / 16, 12)
  })

  it('the feature matrix is the feature vectors of its series', () => {
    const series = [NOISE.slice(0, 64), SEASONAL.slice(0, 64), GRID.slice(0, 64)]
    const m = featureMatrix(series)
    expect(m.names).toEqual(timeSeriesFeatures(series[0] as number[]).names)
    for (const [i, s] of series.entries()) expect(m.rows[i]).toEqual(timeSeriesFeatures(s).values)
  })
})

describe('permutationEntropy is the entropy of the ordinal patterns', () => {
  it('at several orders and delays, normalised and not', () => {
    for (const [name, x] of [
      ['noise', NOISE],
      ['grid', GRID],
      ['seasonal', SEASONAL],
    ] as const)
      for (const order of [2, 3, 4, 5])
        for (const delay of [1, 2, 3]) {
          expect(permutationEntropy(x, order, delay), `${name} ${order} ${delay}`).toBeCloseTo(
            permutationRef(x, order, delay),
            12,
          )
          expect(permutationEntropy(x, order, delay, false), `${name} ${order} ${delay}`).toBeCloseTo(
            permutationRef(x, order, delay, false),
            12,
          )
        }
  })

  it('by hand: a monotone series is 0, an alternating one is ln 2 over ln 6, and infinities tie by position', () => {
    expect(permutationEntropy([1, 2, 3, 4, 5, 6, 7], 3)).toBe(0)
    expect(permutationEntropy([1, 3, 2, 4], 3)).toBeCloseTo(Math.log(2) / Math.log(6), 12)
    // Six windows of [1, Inf, 2, Inf, Inf, 0, 5, -Inf]: the patterns 021, 102, 012, 201, 120 and 201, so five patterns, one of them twice.
    const inf = Number.POSITIVE_INFINITY
    const h = (4 / 6) * Math.log(6) + (2 / 6) * Math.log(3)
    expect(permutationEntropy([1, inf, 2, inf, inf, 0, 5, -inf], 3, 1, false)).toBeCloseTo(h, 12)
    expect(permutationEntropy([1, inf, 2, inf, inf, 0, 5, -inf], 3)).toBeCloseTo(h / Math.log(6), 12)
  })

  it('a gap leaves a number in [0, 1], and refuses what it must', () => {
    const withGap = NOISE.slice(0, 60)
    withGap[30] = Number.NaN
    for (const v of [permutationEntropy(withGap, 3), permutationEntropy(withGap, 4, 2)]) {
      expect(Number.isFinite(v)).toBe(true)
      expect(v).toBeGreaterThan(0)
      expect(v).toBeLessThanOrEqual(1)
    }
    expect(() => permutationEntropy(NOISE, 1)).toThrow(/order/)
    expect(() => permutationEntropy(NOISE.slice(0, 5), 4, 3)).toThrow(/short/)
  })
})
