import { describe, expect, it } from 'vitest'
import { averageRanks, medianOf, splitHalves, splitScores, zScale } from './_draws.ts'

/** The average ranks as the code computed them before the library's argsort: a comparator sort of an index array. */
function ranksBefore(x: Float64Array): Float64Array {
  const n = x.length
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => (x[a] ?? 0) - (x[b] ?? 0))
  const ranks = new Float64Array(n)
  let i = 0
  while (i < n) {
    let j = i
    while (j + 1 < n && x[order[j + 1] ?? 0] === x[order[i] ?? 0]) j++
    for (let k = i; k <= j; k++) ranks[order[k] ?? 0] = (i + j) / 2 + 1
    i = j + 1
  }
  return ranks
}

/** The median as the code computed it before selection: sort a copy. */
function medianBefore(x: Float64Array): number {
  const s = Float64Array.from(x).sort()
  const n = s.length
  if (n === 0) return Number.NaN
  return n % 2 === 1 ? (s[(n - 1) / 2] ?? Number.NaN) : ((s[n / 2 - 1] ?? 0) + (s[n / 2] ?? 0)) / 2
}

/** Lists with ties, zeros of both signs and infinities, of the lengths where the sort kernels change their way. */
function cases(): Float64Array[] {
  let state = 424242
  const next = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state / 4294967296
  }
  return [0, 1, 2, 3, 15, 16, 17, 31, 32, 33, 100, 257, 1000].flatMap((n) =>
    [0, 0.5, 0.05].map((step) =>
      Float64Array.from({ length: n }, () => {
        const u = next()
        if (u < 0.03) return Number.POSITIVE_INFINITY
        if (u < 0.06) return Number.NEGATIVE_INFINITY
        if (u < 0.1) return u < 0.08 ? 0 : -0
        const v = (next() - 0.5) * 10
        return step === 0 ? v : Math.round(v / step) * step
      }),
    ),
  )
}

describe('the ranks and the median of the draws', () => {
  it('average ranks equal those of the comparator sort on lists with ties, zeros and infinities', () => {
    for (const x of cases()) expect(averageRanks(x)).toEqual(ranksBefore(x))
  })
  it('the median equals the sorted median to the last bit, odd and even lengths, signed zeros included', () => {
    for (const x of cases()) expect(medianOf(x)).toBe(medianBefore(x))
    expect(medianOf(Float64Array.of(-0, 0, -0, 0))).toBe(medianBefore(Float64Array.of(-0, 0, -0, 0)))
    expect(Object.is(medianOf(Float64Array.of(0, -0, 5)), 0)).toBe(true)
  })
  it('the median of the draws is NaN for none and passes a NaN as the sort left it', () => {
    expect(medianOf(new Float64Array(0))).toBeNaN()
    expect(medianOf(Float64Array.of(1, Number.NaN, 3, 2, 5))).toBe(
      medianBefore(Float64Array.of(1, Number.NaN, 3, 2, 5)),
    )
  })
})

describe('split scores', () => {
  const d = { data: Float64Array.of(3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8), chains: 2, draws: 6 }
  it('are the rank-normalised split draws, computed once', () => {
    const scores = splitScores(d)
    expect(scores.split()).toEqual(splitHalves(d))
    expect(scores.z()).toEqual(zScale(splitHalves(d)))
    expect(scores.z()).toBe(scores.z())
    expect(scores.split()).toBe(scores.split())
  })
})
