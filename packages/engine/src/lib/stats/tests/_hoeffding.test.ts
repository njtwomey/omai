// Hoeffding's D by the Fenwick-tree counts (_hoeffding.ts) against the pass over all pairs it replaced: the same bits for every
// pairing, with ties in either sample or both, and the statistic and p-value of hoeffdingD pinned to the values of the previous
// implementation (the Hmisc values are in independence.golden.test.ts).
import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../base/index.ts'
import { rankKernel } from '../_ranks.ts'
import { hoeffdingKernel } from './_hoeffding.ts'
import { hoeffdingD } from './independence.ts'

/** A small deterministic generator of uniform numbers (the pins were taken with it). */
function lcg(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
}

/** Hoeffding's D as it was computed before: for every point a pass over all the others for its bivariate rank. */
function direct(x: Float64Array, y: Float64Array): number {
  const n = x.length
  const R = rankKernel(x)
  const S = rankKernel(y)
  let D1 = 0
  let D2 = 0
  let D3 = 0
  for (let i = 0; i < n; i++) {
    let q = 1
    for (let j = 0; j < n; j++) {
      if (i === j) continue
      const lx = (x[j] ?? 0) < (x[i] ?? 0)
      const ex = (x[j] ?? 0) === (x[i] ?? 0)
      const ly = (y[j] ?? 0) < (y[i] ?? 0)
      const ey = (y[j] ?? 0) === (y[i] ?? 0)
      if (lx && ly) q += 1
      else if (ex && ly) q += 0.5
      else if (lx && ey) q += 0.5
      else if (ex && ey) q += 0.25
    }
    const r = R[i] ?? 0
    const s = S[i] ?? 0
    D1 += (q - 1) * (q - 2)
    D2 += (r - 1) * (r - 2) * (s - 1) * (s - 2)
    D3 += (r - 2) * (s - 2) * (q - 1)
  }
  return (30 * ((n - 2) * (n - 3) * D1 + D2 - 2 * (n - 2) * D3)) / (n * (n - 1) * (n - 2) * (n - 3) * (n - 4))
}

interface Case {
  readonly name: string
  readonly n: number
  readonly resamples?: number
  readonly make: (u: () => number, i: number) => readonly [number, number]
}

const cases: readonly Case[] = [
  { name: 'continuous independent', n: 30, make: (u) => [u(), u()] },
  {
    name: 'continuous dependent',
    n: 30,
    make: (u) => {
      const x = u() * 2 - 1
      return [x, x * x + 0.1 * u()]
    },
  },
  { name: 'ties in x', n: 25, make: (u) => [Math.floor(u() * 5), u()] },
  { name: 'ties in y', n: 25, make: (u) => [u(), Math.floor(u() * 5)] },
  {
    name: 'ties in both, dependent',
    n: 40,
    make: (u) => {
      const a = Math.floor(u() * 4)
      return [a, Math.min(3, Math.max(0, a + Math.floor(u() * 3) - 1))]
    },
  },
  { name: 'monotone', n: 60, make: (u, i) => [i + 0.5 * u(), i] },
  { name: 'exact enumeration', n: 6, resamples: 1000, make: (u) => [u(), u()] },
  { name: 'seven points', n: 7, make: (u) => [Math.floor(u() * 3), u()] },
  { name: 'constant x', n: 12, make: (u) => [1, u()] },
  { name: 'both constant', n: 9, make: () => [2, 2] },
  {
    name: 'large dependent',
    n: 200,
    make: (u) => {
      const x = u()
      return [x, Math.sin(6 * x) + 0.3 * u()]
    },
  },
]

function sampleOf(c: Case, seed: number): [Float64Array, Float64Array] {
  const u = lcg(seed)
  const x = new Float64Array(c.n)
  const y = new Float64Array(c.n)
  for (let i = 0; i < c.n; i++) {
    const [a, b] = c.make(u, i)
    x[i] = a
    y[i] = b
  }
  return [x, y]
}

describe('hoeffdingD', () => {
  // [case, statistic, p-value] of hoeffdingD(x, y, { nResamples: 199, seed: 7 }) (1000 resamples for the exact case) taken
  // with the implementation that passed over all pairs for every permutation.
  const pins: readonly (readonly [string, number, number])[] = [
    ['continuous independent', 0.010574993333614023, 0.2],
    ['continuous dependent', 0.1662526490112697, 0.005],
    ['ties in x', -0.007606342932429889, 0.295],
    ['ties in y', -0.010519009975531715, 0.365],
    ['ties in both, dependent', 0.15429257698994542, 0.005],
    ['monotone', 1, 0.005],
    ['exact enumeration', -0.16666666666666666, 0.9555555555555556],
    ['seven points', -0.05952380952380952, 0.295],
    ['constant x', -0.15625, 1],
    ['both constant', -0.42857142857142855, 1],
    ['large dependent', 0.3658577955812861, 0.005],
  ]

  it('keeps the statistic and the p-value of the pass over all pairs, to the bit', () => {
    for (const [k, c] of cases.entries()) {
      const [x, y] = sampleOf(c, 1000 + k)
      const r = hoeffdingD(x, y, { nResamples: c.resamples ?? 199, seed: 7 })
      const [name, statistic, pValue] = pins[k] ?? ['', 0, 0]
      expect(c.name).toBe(name)
      expect(r.statistic, `${c.name}: statistic`).toBe(statistic)
      expect(r.pValue, `${c.name}: p-value`).toBe(pValue)
    }
  })

  it('rejects NaN, which cannot be ranked', () => {
    expect(() => hoeffdingD([1, 2, 3, 4, Number.NaN, 6], [1, 2, 3, 4, 5, 6])).toThrow(OmaiError)
  })
})

describe('hoeffdingKernel', () => {
  it('equals the pass over all pairs to the bit for every pairing of y, ties in either sample or both included', () => {
    const u = lcg(99)
    for (let trial = 0; trial < 240; trial++) {
      const n = 5 + Math.floor(u() * 36)
      // The number of distinct values: 2 (almost all ties), a few, or continuous.
      const kx = [2, 4, 9, 0][trial % 4] ?? 0
      const ky = [0, 3, 5, 2][Math.floor(trial / 4) % 4] ?? 0
      const x = new Float64Array(n)
      const y = new Float64Array(n)
      for (let i = 0; i < n; i++) {
        x[i] = kx === 0 ? u() : Math.floor(u() * kx)
        y[i] = ky === 0 ? u() : Math.floor(u() * ky)
      }
      const statistic = hoeffdingKernel(x, y)
      // Three pairings: the identity, the reverse and a shuffle (the kernel is called repeatedly: its buffers are reused).
      const pairing = new Float64Array(n)
      for (let i = 0; i < n; i++) pairing[i] = i
      const reversed = Float64Array.from(pairing).reverse()
      const shuffled = Float64Array.from(pairing)
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(u() * (i + 1))
        const t = shuffled[i] ?? 0
        shuffled[i] = shuffled[j] ?? 0
        shuffled[j] = t
      }
      for (const p of [pairing, reversed, shuffled, pairing]) {
        const paired = Float64Array.from(p, (k) => y[k] ?? 0)
        expect(statistic(p), `n = ${n}, ${kx} x values, ${ky} y values`).toBe(direct(x, paired))
      }
    }
  })

  it('handles a tie group of every point (x constant) and a single y class', () => {
    const x = new Float64Array(8).fill(3)
    const y = Float64Array.from([5, 1, 4, 1, 5, 9, 2, 6])
    const identity = Float64Array.from({ length: 8 }, (_, i) => i)
    expect(hoeffdingKernel(x, y)(identity)).toBe(direct(x, y))
    const flat = new Float64Array(8).fill(7)
    expect(hoeffdingKernel(y, flat)(identity)).toBe(direct(y, flat))
  })

  it('is 1 for a monotone relation and exactly invariant to increasing transformations of either sample', () => {
    const x = Float64Array.from([3, 1, 4, 15, 9, 2, 6, 5, 35, 8])
    const identity = Float64Array.from({ length: 10 }, (_, i) => i)
    const base = hoeffdingKernel(x, x)(identity)
    expect(base).toBe(1)
    const cubed = Float64Array.from(x, (v) => v ** 3)
    expect(hoeffdingKernel(x, cubed)(identity)).toBe(base)
  })
})
