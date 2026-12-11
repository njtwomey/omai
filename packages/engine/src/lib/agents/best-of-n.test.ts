import { describe, expect, it } from 'vitest'
import { arange, toFlat } from '../tensor/index.ts'
import { bestOfN, bestOfNKlBound, bestOfNRankWeights, tilted } from './best-of-n.ts'

/** Every way of drawing n candidates of m (ordered; distinct ones when there is no replacement). */
function draws(m: number, n: number, replacement: boolean): number[][] {
  if (n === 0) return [[]]
  const shorter = draws(m, n - 1, replacement)
  return shorter.flatMap((d) => toFlat(arange(m)).flatMap((i) => (replacement || !d.includes(i) ? [[...d, i]] : [])))
}

/** The selection law by brute force: the best distinct candidate of each draw, a tie shared equally. */
function enumerated(scores: readonly number[], n: number, replacement: boolean): number[] {
  const all = draws(scores.length, n, replacement)
  const credit = scores.map(() => 0)
  for (const d of all) {
    const distinct = [...new Set(d)]
    const top = Math.max(...distinct.map((i) => scores[i] as number))
    const winners = distinct.filter((i) => scores[i] === top)
    for (const i of winners) credit[i] = (credit[i] as number) + 1 / winners.length / all.length
  }
  return credit
}

const klOf = (w: readonly number[], base: readonly number[]): number =>
  w.reduce((s, v, i) => (v > 0 ? s + v * Math.log(v / (base[i] as number)) : s), 0)

const sum = (v: readonly number[]): number => v.reduce((a, b) => a + b, 0)

describe('bestOfNRankWeights', () => {
  it('has the closed forms with and without replacement', () => {
    // With replacement the rank k of 4 wins two draws with probability (k^2 - (k-1)^2) / 16.
    expect(toFlat(bestOfNRankWeights(4, 2)).map((p) => Math.round(p * 16))).toEqual([1, 3, 5, 7])
    // Without replacement it is (k - 1) / C(4, 2) = (k - 1) / 6.
    const without = toFlat(bestOfNRankWeights(4, 2, { replacement: false }))
    expect(without.map((p) => Math.round(p * 6))).toEqual([0, 1, 2, 3])
    for (const [i, p] of without.entries()) expect(p).toBeCloseTo(i / 6, 12)
  })

  it('is uniform for one draw and all on the top rank for the whole pool without replacement', () => {
    for (const replacement of [true, false]) {
      for (const p of toFlat(bestOfNRankWeights(5, 1, { replacement }))) expect(p).toBeCloseTo(0.2, 12)
    }
    expect(toFlat(bestOfNRankWeights(5, 5, { replacement: false }))).toEqual([0, 0, 0, 0, 1])
  })

  it('stays normalised and finite for a large pool and many draws', () => {
    for (const replacement of [true, false]) {
      const w = toFlat(bestOfNRankWeights(4096, 64, { replacement }))
      expect(w.every((p) => Number.isFinite(p) && p >= 0)).toBe(true)
      expect(sum(w)).toBeCloseTo(1, 9)
    }
    // Without replacement nothing below rank n can be the best.
    expect(sum(toFlat(bestOfNRankWeights(4096, 64, { replacement: false })).slice(0, 63))).toBe(0)
  })

  it('rejects counts that are not positive integers, and n above the pool without replacement', () => {
    expect(() => bestOfNRankWeights(0, 1)).toThrow(/poolSize/)
    expect(() => bestOfNRankWeights(4, 1.5)).toThrow(/n must be a positive integer/)
    expect(() => bestOfNRankWeights(4, 5, { replacement: false })).toThrow(/exceeds the pool/)
    expect(toFlat(bestOfNRankWeights(4, 5)).length).toBe(4)
  })
})

describe('bestOfN', () => {
  const scores = [0.3, -1.2, 0.3, 2.0, 0.9]

  it('matches the brute-force enumeration of every draw, ties and all, with and without replacement', () => {
    for (const replacement of [true, false]) {
      for (const n of [1, 2, 3, 5]) {
        const got = toFlat(bestOfN(scores, n, { replacement }).weights)
        const want = enumerated(scores, n, replacement)
        for (const [i, p] of got.entries())
          expect(p, `n=${n} replacement=${replacement} i=${i}`).toBeCloseTo(want[i] as number, 12)
      }
    }
  })

  it('shares the mass of tied candidates equally', () => {
    const w = toFlat(bestOfN(scores, 3).weights)
    expect(w[0]).toBeCloseTo(w[2] as number, 14)
    expect(sum(w)).toBeCloseTo(1, 12)
  })

  it('gives each candidate the same probability whatever the order of the pool', () => {
    const shuffled = [2.0, 0.3, 0.9, -1.2, 0.3]
    const a = toFlat(bestOfN(scores, 4).weights)
    const b = toFlat(bestOfN(shuffled, 4).weights)
    // The candidate scoring 2.0 sits at index 3 and then index 0; -1.2 at index 1 and then 3.
    expect(b[0]).toBeCloseTo(a[3] as number, 14)
    expect(b[3]).toBeCloseTo(a[1] as number, 14)
    expect(b[2]).toBeCloseTo(a[4] as number, 14)
  })

  it('is the uniform draw with no divergence for one draw, and for a pool of equal scores', () => {
    const one = bestOfN(scores, 1)
    expect(one.kl).toBeLessThan(1e-12)
    for (const p of toFlat(one.weights)) expect(p).toBeCloseTo(0.2, 12)
    expect(bestOfN([1, 1, 1, 1], 6).kl).toBeLessThan(1e-12)
  })

  it('has the KL of its weights from the uniform pool, below log n - (n - 1) / n and close to it for a big pool', () => {
    const small = bestOfN([1, 2, 3, 4], 2)
    expect(small.kl).toBeCloseTo(klOf([1 / 16, 3 / 16, 5 / 16, 7 / 16], [0.25, 0.25, 0.25, 0.25]), 12)
    const pool = toFlat(arange(400))
    for (const n of [2, 8]) {
      const exact = bestOfN(pool, n).kl
      const bound = bestOfNKlBound(n)
      expect(exact).toBeLessThanOrEqual(bound)
      expect(bound - exact).toBeLessThan(0.02 * bound)
    }
    expect(bestOfNKlBound(1)).toBe(0)
    expect(() => bestOfNKlBound(0.5)).toThrow(/at least 1/)
  })

  it('takes expectations of other values and sharpens them with n', () => {
    const gold = [10, 20, 30, 40]
    const proxy = [1, 2, 3, 4]
    let previous = -Infinity
    for (const n of [1, 2, 3, 8]) {
      const pick = bestOfN(proxy, n)
      const value = pick.expect(gold)
      expect(value).toBeGreaterThan(previous)
      previous = value
    }
    expect(bestOfN(proxy, 2).expect(gold)).toBeCloseTo((10 + 60 + 150 + 280) / 16, 12)
    expect(() => bestOfN(proxy, 2).expect([1, 2, 3])).toThrow(/one entry per candidate/)
  })

  it('rejects an empty or NaN pool and a bad n', () => {
    expect(() => bestOfN([], 1)).toThrow(/non-empty/)
    expect(() => bestOfN([1, Number.NaN], 1)).toThrow(/NaN/)
    expect(() => bestOfN([1, 2], 3, { replacement: false })).toThrow(/exceeds the pool/)
  })

  it('handles a pool of one', () => {
    expect(toFlat(bestOfN([3], 4).weights)).toEqual([1])
  })
})

describe('tilted', () => {
  const scores = [0.3, -1.2, 0.3, 2.0, 0.9]

  it('is the softmax of score / beta on the uniform pool, with two candidates in closed form', () => {
    const two = tilted([0, 1], 1)
    expect(toFlat(two.weights)[1]).toBeCloseTo(Math.E / (1 + Math.E), 12)
    const beta = 0.7
    const unnormalised = scores.map((s) => Math.exp(s / beta))
    const total = sum(unnormalised)
    for (const [i, p] of toFlat(tilted(scores, beta).weights).entries())
      expect(p).toBeCloseTo((unnormalised[i] as number) / total, 12)
  })

  it('has KL equal to E[score] / beta - log E_base[exp(score / beta)]', () => {
    for (const beta of [0.2, 1, 5]) {
      const pick = tilted(scores, beta)
      const logZ = Math.log(sum(scores.map((s) => Math.exp(s / beta))) / scores.length)
      expect(pick.kl).toBeCloseTo(pick.expect(scores) / beta - logZ, 12)
    }
  })

  it('returns the base for a huge beta and the best candidates, tied ones sharing, for a tiny beta', () => {
    const flat = toFlat(tilted(scores, Number.POSITIVE_INFINITY).weights)
    for (const p of flat) expect(p).toBeCloseTo(0.2, 12)
    const sharp = toFlat(tilted([1, 3, 3, 2], 1e-3).weights)
    expect(sharp[1]).toBeCloseTo(0.5, 9)
    expect(sharp[2]).toBeCloseTo(0.5, 9)
    expect(sharp[0]).toBeLessThan(1e-9)
  })

  it('tilts a non-uniform base, normalising it, and drops a candidate whose base is zero', () => {
    const base = [0.5, 0.3, 0.2]
    const s = [1, 0, 2]
    const want = base.map((b, i) => b * Math.exp((s[i] as number) / 0.5))
    const total = sum(want)
    const pick = tilted(s, 0.5, { logBase: base.map(Math.log) })
    for (const [i, p] of toFlat(pick.weights).entries()) expect(p).toBeCloseTo((want[i] as number) / total, 12)
    expect(pick.kl).toBeCloseTo(
      klOf(
        want.map((v) => v / total),
        base,
      ),
      12,
    )
    // Log-probabilities that do not sum to one give the same law.
    const shifted = toFlat(tilted(s, 0.5, { logBase: base.map((b) => Math.log(b) + 3) }).weights)
    for (const [i, p] of toFlat(pick.weights).entries()) expect(shifted[i]).toBeCloseTo(p, 12)
    const removed = tilted(s, 0.5, { logBase: [0, Number.NEGATIVE_INFINITY, 0] })
    expect(toFlat(removed.weights)[1]).toBe(0)
    expect(Number.isFinite(removed.kl)).toBe(true)
  })

  it('has the largest expected score of any distribution with its KL, which best-of-n falls below', () => {
    const pool = toFlat(arange(60)).map((i) => 2 * Math.sin(1.7 * i) + 0.01 * i)
    for (const [n, replacement] of [
      [2, true],
      [4, true],
      [8, false],
    ] as const) {
      const best = bestOfN(pool, n, { replacement })
      // Bisect log10(beta) for the tilted law with the same KL (the KL falls as beta rises).
      let lo = -3
      let hi = 3
      for (let step = 0; step < 60; step++) {
        const mid = (lo + hi) / 2
        if (tilted(pool, 10 ** mid).kl > best.kl) lo = mid
        else hi = mid
      }
      const matched = tilted(pool, 10 ** hi)
      expect(matched.kl).toBeCloseTo(best.kl, 8)
      expect(matched.expect(pool)).toBeGreaterThan(best.expect(pool) + 1e-4)
    }
  })

  it('rejects a bad beta, non-finite scores and a mismatched base', () => {
    expect(() => tilted(scores, 0)).toThrow(/beta must be positive/)
    expect(() => tilted(scores, -1)).toThrow(/beta must be positive/)
    expect(() => tilted([1, Number.POSITIVE_INFINITY], 1)).toThrow(/finite/)
    expect(() => tilted([1, 2], 1, { logBase: [0] })).toThrow(/one entry per candidate/)
  })
})
