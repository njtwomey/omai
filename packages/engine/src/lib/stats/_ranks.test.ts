import { describe, expect, it } from 'vitest'
import { rankKernel, type TieMethod } from './_ranks.ts'

/** The ranks as the kernel computed them before the library's argsort: a comparator sort of an index array. */
function ranksBefore(x: ArrayLike<number>, method: TieMethod): Float64Array {
  const n = x.length
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => (x[a] ?? 0) - (x[b] ?? 0) || a - b)
  const ranks = new Float64Array(n)
  let dense = 0
  let i = 0
  while (i < n) {
    let j = i
    while (j + 1 < n && x[idx[j + 1] ?? 0] === x[idx[i] ?? 0]) j++
    dense++
    for (let k = i; k <= j; k++) {
      const at = idx[k] ?? 0
      if (method === 'average') ranks[at] = (i + j) / 2 + 1
      else if (method === 'min') ranks[at] = i + 1
      else if (method === 'max') ranks[at] = j + 1
      else if (method === 'dense') ranks[at] = dense
      else ranks[at] = k + 1
    }
    i = j + 1
  }
  return ranks
}

/** Lists with ties, zeros of both signs and infinities, of the lengths where the sort kernels change their way. */
function cases(): number[][] {
  let state = 77
  const next = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state / 4294967296
  }
  return [0, 1, 2, 15, 16, 17, 33, 100, 300].flatMap((n) =>
    [0, 0.5, 0.05].map((step) =>
      Array.from({ length: n }, () => {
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

describe('rankKernel', () => {
  it('equals the ranks of the comparator sort for every tie method, ties, signed zeros and infinities included', () => {
    for (const x of cases())
      for (const method of ['average', 'min', 'max', 'dense', 'ordinal'] as const)
        expect(rankKernel(x, method)).toEqual(ranksBefore(x, method))
  })
  it('rejects NaN with the name it is given', () => {
    expect(() => rankKernel([1, Number.NaN], 'average', 'spearman')).toThrow('spearman: NaN values cannot be ranked')
  })
})
