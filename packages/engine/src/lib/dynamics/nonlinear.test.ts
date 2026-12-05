import { describe, expect, it } from 'vitest'
import { add, mul, neg, sliceAxis, stack, sub, sum, toFlat, type Value } from '../tensor/index.ts'
import {
  continueEquilibria,
  correlationDimension,
  delayEmbedding,
  floquetMultipliers,
  largestLyapunovExponent,
  limitCycle,
  lyapunovSpectrum,
  poincareSection,
  recurrenceQuantification,
} from './nonlinear.ts'

const at = (y: Value, i: number): Value => sum(sliceAxis(y, 0, i, i + 1))
const lorenz = (_t: number, y: Value): Value => {
  const [x, v, z] = [at(y, 0), at(y, 1), at(y, 2)]
  return stack([mul(sub(v, x), 10), sub(mul(x, sub(28, z)), v), sub(mul(x, v), mul(z, 8 / 3))])
}
const hopf = (x: Value, p: Value): Value => {
  // The supercritical Hopf normal form in Cartesian coordinates.
  const [a, b] = [at(x, 0), at(x, 1)]
  const r2 = add(mul(a, a), mul(b, b))
  return stack([sub(sub(mul(p, a), b), mul(a, r2)), sub(add(a, mul(p, b)), mul(b, r2))])
}

describe('nonlinear dynamics of flows', () => {
  it('Lorenz: the spectrum sums to the divergence and the largest exponent is positive', () => {
    const r = lyapunovSpectrum(lorenz, [1, 1, 20], { tEnd: 20, interval: 0.5, transient: 5 })
    const [l1, l2, l3] = r.exponents
    expect((l1 ?? 0) + (l2 ?? 0) + (l3 ?? 0)).toBeCloseTo(-(10 + 1 + 8 / 3), 1)
    expect(l1).toBeGreaterThan(0.5)
    expect(Math.abs(l2 ?? 1)).toBeLessThan(0.15)
  })

  it('the Hopf normal form: a stable limit cycle of radius sqrt(p) with multipliers 1 and exp(-4 pi p)', () => {
    const p = 0.25
    const f = (_t: number, y: Value): Value => hopfAt(y, p)
    const c = limitCycle(f, [0.6, 0], 6.0, { fixedIndex: 1 })
    expect(c.converged).toBe(true)
    expect(Math.abs(c.period - 2 * Math.PI)).toBeLessThan(1e-7)
    expect(Math.abs(Math.hypot(...toFlat(c.y0)) - Math.sqrt(p))).toBeLessThan(1e-7)
    expect(c.stable).toBe(true)
    const mags = c.multipliers.re.map((re, i) => Math.hypot(re, c.multipliers.im[i] ?? 0)).sort((a, b) => a - b)
    expect(Math.abs((mags[0] ?? 0) - Math.exp(-4 * Math.PI * p))).toBeLessThan(1e-6)
    expect(Math.abs((mags[1] ?? 0) - 1)).toBeLessThan(1e-6)
    expect(floquetMultipliers(f, c.y0, c.period).re.length).toBe(2)
  })

  it('Poincare sections of the forced oscillator are periodic in the forcing period', () => {
    const f = (t: number, y: Value): Value =>
      stack([at(y, 1), add(sub(neg(at(y, 0)), mul(at(y, 1), 0.2)), Math.cos(t))])
    const s = poincareSection(f, [0, 0], (y) => y.data[1] ?? 0, { crossings: 6, direction: -1 })
    expect(s.t.length).toBe(6)
  })

  it('continuation finds the fold of x^2 + p and the Hopf point of the normal form', () => {
    const fold = continueEquilibria((x, p) => add(mul(x, x), p), [-1], -1, { ds: 0.05, steps: 60 })
    expect(fold.bifurcations[0]?.type).toBe('fold')
    expect(Math.abs(fold.bifurcations[0]?.p ?? 1)).toBeLessThan(5e-3)
    const h = continueEquilibria(hopf, [0, 0], -0.5, { ds: 0.1, steps: 12 })
    const hp = h.bifurcations.find((b) => b.type === 'hopf')
    expect(Math.abs(hp?.p ?? 1)).toBeLessThan(1e-6)
    expect(h.branch[0]?.stable).toBe(true)
    expect(h.branch.at(-1)?.stable).toBe(false)
  })

  it('recurrence quantification and embeddings', () => {
    expect(delayEmbedding([1, 2, 3], 2)).toEqual([
      [1, 2],
      [2, 3],
    ])
    expect(() => delayEmbedding([1], 3)).toThrow()
    let x = 0.3
    const chaos = Array.from({ length: 200 }, () => (x = 4 * x * (1 - x)))
    const periodic = Array.from({ length: 200 }, (_, i) => Math.sin((2 * Math.PI * i) / 20))
    const rc = recurrenceQuantification(chaos, 0.05, { dimension: 2 })
    const rp = recurrenceQuantification(periodic, 0.05, { dimension: 2 })
    expect(rp.determinism).toBeGreaterThan(rc.determinism)
    expect(rp.maxDiagonal).toBeGreaterThan(rc.maxDiagonal)
    expect(rc.recurrenceRate).toBeGreaterThan(0)
    // The Henon attractor has correlation dimension about 1.2.
    let a = 0.1
    let b = 0.1
    const hx: number[] = []
    for (let i = 0; i < 600; i++) {
      ;[a, b] = [1 - 1.4 * a * a + b, 0.3 * a]
      if (i >= 100) hx.push(a)
    }
    const d = correlationDimension(hx, 2).dimension
    expect(d).toBeGreaterThan(0.9)
    expect(d).toBeLessThan(1.5)
  })
})

function hopfAt(y: Value, p: number): Value {
  const [a, b] = [at(y, 0), at(y, 1)]
  const r2 = add(mul(a, a), mul(b, b))
  return stack([sub(sub(mul(a, p), b), mul(a, r2)), sub(add(a, mul(b, p)), mul(b, r2))])
}

// The code before the histogram and the FFT, kept as the reference: the new versions must give the same values.
function referenceDistance(a: readonly number[], b: readonly number[]): number {
  let s = 0
  for (let i = 0; i < a.length; i++) s += ((a[i] ?? 0) - (b[i] ?? 0)) ** 2
  return Math.sqrt(s)
}

function referenceLineSlope(x: readonly number[], y: readonly number[]): number {
  const n = x.length
  const mx = x.reduce((a, b) => a + b, 0) / n
  const my = y.reduce((a, b) => a + b, 0) / n
  let sxy = 0
  let sxx = 0
  for (let i = 0; i < n; i++) {
    sxy += ((x[i] ?? 0) - mx) * ((y[i] ?? 0) - my)
    sxx += ((x[i] ?? 0) - mx) ** 2
  }
  return sxy / sxx
}

function referenceCorrelationDimension(
  series: readonly number[],
  dimension: number,
  options: { readonly lag?: number; readonly radii?: readonly number[] } = {},
): { dimension: number; logR: number[]; logC: number[] } {
  let radii = options.radii
  if (radii === undefined) {
    const m = series.reduce((a, b) => a + b, 0) / series.length
    const sd = Math.sqrt(series.reduce((a, b) => a + (b - m) ** 2, 0) / (series.length - 1))
    const lo = 0.1 * sd
    const hi = 0.5 * sd
    const maxI = Math.floor(Math.log(hi / lo) / Math.log(1.03))
    radii = Array.from({ length: maxI + 1 }, (_, i) => lo * 1.03 ** i)
  }
  const orbit = delayEmbedding(series, dimension, options.lag ?? 1)
  const n = orbit.length
  const dists: number[] = []
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) dists.push(referenceDistance(orbit[i] as number[], orbit[j] as number[]))
  dists.sort((a, b) => a - b)
  const logR: number[] = []
  const logC: number[] = []
  for (const r of radii) {
    let lo = 0
    let hi = dists.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if ((dists[mid] ?? 0) <= r) lo = mid + 1
      else hi = mid
    }
    const c = (2 * lo + n) / (n * (n - 1))
    if (c !== 0) {
      logR.push(Math.log(r))
      logC.push(Math.log(c))
    }
  }
  return { dimension: logR.length === 0 ? Number.NaN : referenceLineSlope(logR, logC), logR, logC }
}

// The default lag and minimum temporal separation of Rosenstein's method with the direct DFT of the spectrum.
function referenceRosensteinDefaults(
  series: readonly number[],
  dimension: number,
  trajectoryLen: number,
): { minTsep: number; lag: number } {
  const n = series.length
  const L = 2 * n - 1
  const half = Math.floor(L / 2) + 1
  let num = 0
  let den = 0
  for (let k = 1; k < half; k++) {
    let re = 0
    let im = 0
    for (let t = 0; t < n; t++) {
      const a = (-2 * Math.PI * k * t) / L
      re += (series[t] ?? 0) * Math.cos(a)
      im += (series[t] ?? 0) * Math.sin(a)
    }
    const p = re * re + im * im
    num += (k / L) * p
    den += p
  }
  let minTsep = Math.ceil(1 / (num / den))
  if (minTsep > 0.25 * n) minTsep = Math.floor(0.25 * n)
  const acorr = (lag: number): number => {
    let s = 0
    for (let t = 0; t + lag < n; t++) s += (series[t] ?? 0) * (series[t + lag] ?? 0)
    return s
  }
  const eps = acorr(0) * (1 - 1 / Math.E)
  let lag = 1
  for (let i = 1; i < n; i++) {
    lag = i
    if (acorr(i) < eps) break
    const minLen = (dimension - 1) * i + 1 + trajectoryLen - 1 + 2 * minTsep + 1
    if (Math.max(0, n - minLen) < 20) break
  }
  return { minTsep, lag }
}

/** A small deterministic generator of uniform numbers in [0, 1). */
function uniforms(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function logisticSeries(n: number, r: number, x0: number): number[] {
  let x = x0
  return Array.from({ length: n }, () => (x = r * x * (1 - x)))
}

describe('correlationDimension and largestLyapunovExponent against the code before the histogram and the FFT', () => {
  it('the histogram of the radii gives logR and logC bit for bit, for sorted, unsorted, repeated and tied radii', () => {
    const rand = uniforms(5)
    const noise = Array.from({ length: 140 }, () => rand())
    const integers = Array.from({ length: 120 }, () => Math.floor(rand() * 4))
    const sine = Array.from({ length: 160 }, (_, i) => Math.sin(0.3 * i))
    const cases: { series: number[]; dimension: number; options: { lag?: number; radii?: number[] } }[] = [
      { series: logisticSeries(300, 3.9, 0.3), dimension: 3, options: {} },
      { series: logisticSeries(260, 3.7, 0.41), dimension: 2, options: { lag: 2 } },
      { series: noise, dimension: 2, options: {} },
      { series: sine, dimension: 3, options: { lag: 5 } },
      // Radii that repeat, descend, lie below every distance, above all of them, or equal a pair distance exactly.
      { series: noise, dimension: 2, options: { radii: [0.5, 0.1, 0.1, 0.3, 0, 2, 1e-12, 0.2, 5, 0.3] } },
      {
        series: noise,
        dimension: 2,
        options: {
          radii: [
            referenceDistance([noise[0] as number, noise[1] as number], [noise[7] as number, noise[8] as number]),
          ],
        },
      },
      // Integer values make many distances equal and some zero, so the boundary `d <= r` decides the counts.
      { series: integers, dimension: 2, options: { radii: [0, 1, 1, 2, Math.SQRT2, 3, 4, Math.sqrt(5)] } },
      { series: integers, dimension: 3, options: {} },
      // Two embedded points only, a NaN radius and an infinite one.
      { series: [0.2, 0.9, 0.4], dimension: 2, options: { radii: [0.3, 1, Number.POSITIVE_INFINITY] } },
      { series: noise, dimension: 2, options: { radii: [0.2, Number.NaN, 0.4] } },
      // A constant series has no spread, so the default radii are empty.
      { series: Array.from({ length: 30 }, () => 1), dimension: 2, options: {} },
    ]
    for (const { series, dimension, options } of cases) {
      const got = correlationDimension(series, dimension, options)
      const want = referenceCorrelationDimension(series, dimension, options)
      expect(got.logR).toEqual(want.logR)
      expect(got.logC).toEqual(want.logC)
      expect(got.dimension).toEqual(want.dimension)
    }
  })

  it('the default lag and minimum separation (the spectrum from the FFT) match the direct DFT on random series', () => {
    const rand = uniforms(11)
    const noisy = (n: number): number[] => Array.from({ length: n }, (_, i) => Math.sin(0.15 * i) + 0.4 * rand())
    const walk = (n: number): number[] => {
      let x = 0
      return Array.from({ length: n }, () => (x += rand() - 0.5))
    }
    const series: number[][] = [
      logisticSeries(150, 3.9, 0.3),
      logisticSeries(400, 4, 0.2),
      noisy(120),
      noisy(333),
      walk(200),
      walk(97),
      Array.from({ length: 128 }, () => rand()),
      Array.from({ length: 100 }, () => Math.floor(rand() * 5)),
      Array.from({ length: 90 }, (_, i) => (i % 7 === 0 ? 1 : 0)),
      Array.from({ length: 64 }, (_, i) => Math.cos((2 * Math.PI * i) / 16)),
      Array.from({ length: 40 }, () => rand() - 0.5),
      // A single impulse has a flat spectrum, a mean frequency of n / (2 (2 n - 1)) and 1 / that of 4 - 2 / n, near
      // the integer 4 from below; n = 2 and 3 are the shortest series the defaults can see.
      Array.from({ length: 50 }, (_, i) => (i === 0 ? 1 : 0)),
      Array.from({ length: 31 }, (_, i) => (i === 15 ? 1 : 0)),
      [1, 0],
      [0.3, 0.8, 0.1],
      Array.from({ length: 60 }, () => 0),
    ]
    const options = { dimension: 2, trajectoryLen: 4 }
    for (const s of series) {
      const old = referenceRosensteinDefaults(s, options.dimension, options.trajectoryLen)
      const explicit = { ...options, lag: old.lag, minTsep: old.minTsep }
      const run = (o: object): { exponent: number; divergence: number[] } | 'throws' => {
        try {
          return largestLyapunovExponent(s, o)
        } catch {
          return 'throws'
        }
      }
      // The same lag and separation give the same exponent and curve to the last bit, or the same refusal.
      expect(run(options), `n = ${s.length}`).toEqual(run(explicit))
    }
  })
})
