import { describe, expect, it } from 'vitest'
import { binomial } from '../dists/index.ts'
import { ndtr, normalPdf } from '../numerics/special/index.ts'
import { key } from '../random/index.ts'
import { full, item, toFlat } from '../tensor/index.ts'
import {
  bestOfNCurve,
  majorityVoteAccuracy,
  majorityVoteLimit,
  rolloutValues,
  verifierCeiling,
  verifierSelectionAccuracy,
} from './answer-selection.ts'

/** Every way k samples can fall into the correct answer and m wrong ones, with the multinomial probability and the winner's share. */
function bruteVote(k: number, p: number, m: number): number {
  const q = (1 - p) / m
  const factorial = (n: number): number => (n <= 1 ? 1 : n * factorial(n - 1))
  let total = 0
  const walk = (cell: number, left: number, counts: number[]): void => {
    if (cell === m) {
      const all = [...counts, left]
      const top = Math.max(...all)
      // The correct answer is the last entry.
      if (left < top) return
      const tied = all.filter((c) => c === top).length
      const ways = factorial(k) / all.reduce((acc, c) => acc * factorial(c), 1)
      const prob = ways * p ** left * q ** (k - left)
      total += prob / tied
      return
    }
    for (let c = 0; c <= left; c++) walk(cell + 1, left - c, [...counts, c])
  }
  walk(0, k, [])
  return total
}

describe('majorityVoteAccuracy', () => {
  it('equals the sum over every multinomial outcome with ties split at random', () => {
    for (const m of [1, 2, 3, 4]) {
      for (const k of [1, 2, 3, 4, 5, 6, 8]) {
        for (const p of [0.1, 0.3, 0.55, 0.8]) {
          expect(majorityVoteAccuracy(k, p, m)).toBeCloseTo(bruteVote(k, p, m), 11)
        }
      }
    }
  })

  it('is the chance of more than half correct when there is one wrong answer, half the tie when k is even', () => {
    const dist = binomial(101, 0.55)
    expect(majorityVoteAccuracy(101, 0.55, 1)).toBeCloseTo(item(dist.sf(50)), 11)
    const even = binomial(100, 0.55)
    expect(majorityVoteAccuracy(100, 0.55, 1)).toBeCloseTo(item(even.sf(50)) + 0.5 * item(even.prob(50)), 11)
  })

  it('is exactly the tie share for every k when all answers are equally likely', () => {
    for (const [m, ks] of [
      [3, [1, 7, 50, 200]],
      [1, [1, 2, 9, 120]],
      [9, [1, 12, 80]],
    ] as const) {
      for (const k of ks) expect(majorityVoteAccuracy(k, 1 / (m + 1), m)).toBeCloseTo(1 / (m + 1), 9)
    }
  })

  it('stays finite and ends at the limit for k in the hundreds', () => {
    const a10 = majorityVoteAccuracy(10, 0.3, 5)
    const a100 = majorityVoteAccuracy(100, 0.3, 5)
    const a300 = majorityVoteAccuracy(300, 0.3, 5)
    expect(a10).toBeLessThan(a100)
    expect(a100).toBeLessThan(a300)
    expect(a300).toBeGreaterThan(0.9999)
    expect(a300).toBeLessThanOrEqual(1 + 1e-12)
    expect(majorityVoteLimit(0.3, 5)).toBe(1)
    // A correct answer less likely than each wrong one loses more often as the vote grows.
    expect(majorityVoteLimit(0.1, 4)).toBe(0)
    expect(majorityVoteAccuracy(300, 0.1, 4)).toBeLessThan(majorityVoteAccuracy(20, 0.1, 4))
    expect(majorityVoteAccuracy(300, 0.1, 4)).toBeLessThan(0.05)
  })

  it('rises with the chance of a correct sample and handles the ends', () => {
    let last = -1
    for (const p of [0, 0.05, 0.1, 0.2, 0.4, 0.7, 1]) {
      const a = majorityVoteAccuracy(15, p, 3)
      expect(a).toBeGreaterThanOrEqual(last)
      last = a
    }
    expect(majorityVoteAccuracy(15, 0, 3)).toBe(0)
    expect(majorityVoteAccuracy(15, 1, 3)).toBe(1)
    expect(majorityVoteAccuracy(1, 0.37, 6)).toBeCloseTo(0.37, 12)
  })

  it('has a limit that is the tie share at equality and refuses bad arguments', () => {
    expect(majorityVoteLimit(0.2, 4)).toBeCloseTo(0.2, 12)
    expect(majorityVoteLimit(0.25, 3)).toBeCloseTo(0.25, 12)
    expect(() => majorityVoteAccuracy(0, 0.5, 2)).toThrow(/positive integer/)
    expect(() => majorityVoteAccuracy(5, 0.5, 0)).toThrow(/positive integer/)
    expect(() => majorityVoteAccuracy(5, 1.5, 2)).toThrow(/\[0, 1\]/)
    expect(() => majorityVoteLimit(0.5, 0)).toThrow(/positive integer/)
  })
})

describe('verifierSelectionAccuracy', () => {
  /** Every sample is (correct or wrong) and (accepted or not): enumerate all outcomes of n samples. */
  function brute(n: number, p: number, tpr: number, fpr: number): number {
    const cells = [
      { right: 1, accepted: 1, prob: p * tpr },
      { right: 1, accepted: 0, prob: p * (1 - tpr) },
      { right: 0, accepted: 1, prob: (1 - p) * fpr },
      { right: 0, accepted: 0, prob: (1 - p) * (1 - fpr) },
    ]
    let total = 0
    const walk = (i: number, prob: number, right: number, accepted: number, acceptedRight: number): void => {
      if (i === n) {
        total += prob * (accepted > 0 ? acceptedRight / accepted : right / n)
        return
      }
      for (const c of cells)
        walk(i + 1, prob * c.prob, right + c.right, accepted + c.accepted, acceptedRight + c.right * c.accepted)
    }
    walk(0, 1, 0, 0, 0)
    return total
  }

  it('matches the enumeration of all outcomes', () => {
    for (const [p, tpr, fpr] of [
      [0.3, 0.9, 0.2],
      [0.5, 1, 0],
      [0.1, 0.6, 0.6],
      [0.7, 0.4, 0.05],
    ] as const) {
      for (const n of [1, 2, 3, 5]) {
        expect(verifierSelectionAccuracy(n, p, tpr, fpr)).toBeCloseTo(brute(n, p, tpr, fpr), 12)
      }
    }
  })

  it('reaches the verifier precision as n grows, coverage for a perfect verifier, p for a useless one', () => {
    expect(verifierCeiling(0.2, 0.9, 0.1)).toBeCloseTo(0.18 / 0.26, 12)
    expect(verifierSelectionAccuracy(5000, 0.2, 0.9, 0.1)).toBeCloseTo(verifierCeiling(0.2, 0.9, 0.1), 9)
    expect(verifierSelectionAccuracy(6, 0.2, 1, 0)).toBeCloseTo(1 - 0.8 ** 6, 12)
    expect(verifierSelectionAccuracy(9, 0.2, 0.5, 0.5)).toBeCloseTo(0.2, 12)
    expect(verifierCeiling(0.2, 0, 0)).toBe(0)
    expect(() => verifierSelectionAccuracy(0, 0.2, 0.5, 0.5)).toThrow(/at least 1/)
    expect(() => verifierSelectionAccuracy(2, 0.2, 1.2, 0.5)).toThrow(/tpr/)
  })
})

describe('bestOfNCurve', () => {
  const phi = (x: number): number => item(normalPdf(x))
  const Phi = (x: number): number => item(ndtr(x))
  /** The mean of the larger of two normals (Clark 1961). */
  const maxMean = (m1: number, s1: number, m2: number, s2: number): number => {
    const theta = Math.hypot(s1, s2)
    const a = (m1 - m2) / theta
    return m1 * Phi(a) + m2 * Phi(-a) + theta * phi(a)
  }

  it('is the chance of a correct sample and its mean score for one sample', () => {
    const c = bestOfNCurve({ p: 0.4, separation: 2, wrongSpread: 1.5 }, [1])
    expect(toFlat(c.accuracy)[0]).toBeCloseTo(0.4, 7)
    expect(toFlat(c.score)[0]).toBeCloseTo(0.4 * 2, 7)
  })

  it('matches the closed forms for two samples', () => {
    for (const [p, d, s] of [
      [0.4, 2, 1],
      [0.25, 1, 1.5],
      [0.7, 0.5, 2],
    ] as const) {
      const c = bestOfNCurve({ p, separation: d, wrongSpread: s }, [2])
      const accuracy = p * p + 2 * p * (1 - p) * Phi(d / Math.hypot(1, s))
      const score =
        p * p * maxMean(d, 1, d, 1) + 2 * p * (1 - p) * maxMean(d, 1, 0, s) + (1 - p) * (1 - p) * maxMean(0, s, 0, s)
      expect(toFlat(c.accuracy)[0]).toBeCloseTo(accuracy, 7)
      expect(toFlat(c.score)[0]).toBeCloseTo(score, 7)
    }
  })

  it('rises with n when wrong answers are no wider than correct ones, and falls when they are wider', () => {
    const same = toFlat(bestOfNCurve({ p: 0.2, separation: 1.5 }, [1, 2, 4, 8, 16, 64, 512]).accuracy)
    for (let i = 1; i < same.length; i++) expect(same[i] as number).toBeGreaterThan(same[i - 1] as number)
    expect(same[same.length - 1]).toBeGreaterThan(0.95)
    const wide = toFlat(bestOfNCurve({ p: 0.4, separation: 1.5, wrongSpread: 1.6 }, [1, 4, 16, 256, 4096]).accuracy)
    expect(wide[4]).toBeLessThan(wide[2] as number)
    expect(wide[4]).toBeLessThan(0.2)
    // The mean score of the pick rises with n whatever the spread.
    const score = toFlat(bestOfNCurve({ p: 0.4, separation: 1.5, wrongSpread: 1.6 }, [1, 4, 16, 256]).score)
    for (let i = 1; i < score.length; i++) expect(score[i] as number).toBeGreaterThan(score[i - 1] as number)
  })

  it('gives the same numbers for a list of n as for each n alone, and rejects bad input', () => {
    const model = { p: 0.3, separation: 1 }
    const together = bestOfNCurve(model, [1, 3, 10])
    ;[1, 3, 10].forEach((n, i) => {
      const one = bestOfNCurve(model, [n])
      expect(toFlat(together.accuracy)[i]).toBeCloseTo(toFlat(one.accuracy)[0] as number, 12)
      expect(toFlat(together.score)[i]).toBeCloseTo(toFlat(one.score)[0] as number, 12)
    })
    expect(() => bestOfNCurve({ p: 1.2, separation: 1 }, [1])).toThrow(/\[0, 1\]/)
    expect(() => bestOfNCurve({ p: 0.5, separation: 1, wrongSpread: 0 }, [1])).toThrow(/positive/)
    expect(() => bestOfNCurve(model, [0])).toThrow(/at least 1/)
  })
})

describe('rolloutValues', () => {
  it('counts none and all of the rollouts at the ends and gives hard labels', () => {
    const r = rolloutValues([0, 1], 8, key(0))
    expect(toFlat(r.successes)).toEqual([0, 8])
    expect(toFlat(r.estimate)).toEqual([0, 1])
    expect(toFlat(r.standardError)).toEqual([0, 0])
    expect(toFlat(r.hard)).toEqual([0, 1])
  })

  it('has estimates around the true value with the binomial standard error', () => {
    const r = rolloutValues(full([4000], 0.3), 10, key(3))
    const est = toFlat(r.estimate)
    const mean = est.reduce((a, b) => a + b, 0) / est.length
    expect(mean).toBeGreaterThan(0.285)
    expect(mean).toBeLessThan(0.315)
    const hard = toFlat(r.hard).reduce((a, b) => a + b, 0) / est.length
    expect(hard).toBeGreaterThan(1 - 0.7 ** 10 - 0.01)
    expect(hard).toBeLessThan(1 - 0.7 ** 10 + 0.01)
    const e = est[0] as number
    expect(toFlat(r.standardError)[0]).toBeCloseTo(Math.sqrt((e * (1 - e)) / 10), 12)
    expect(() => rolloutValues([0.5], 0, key(0))).toThrow(/positive integer/)
  })
})
