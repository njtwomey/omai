import { describe, expect, it } from 'vitest'
import { OmaiError } from '../base/index.ts'
import { key, uniform } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { averageRank, greedyPortfolio, greedyPortfolioAlgorithm, leaveOneTaskOut, portfolioLoss } from './portfolio.ts'

// Plain-array reference: the portfolio loss of a set of rows, with the largest entry for the empty set.
const loss = (table: number[][], rows: number[]): number => {
  const tasks = table[0]?.length ?? 0
  const worst = Math.max(...table.flat())
  let total = 0
  for (let j = 0; j < tasks; j++)
    total += rows.length === 0 ? worst : Math.min(...rows.map((i) => table[i]?.[j] ?? worst))
  return total / tasks
}
const subsets = (n: number, k: number): number[][] => {
  const out: number[][] = []
  const walk = (from: number, chosen: number[]): void => {
    if (chosen.length === k) out.push(chosen)
    else for (let i = from; i < n; i++) walk(i + 1, [...chosen, i])
  }
  walk(0, [])
  return out
}
const randomTable = (seed: number, n: number, t: number): number[][] =>
  toArray(uniform(key(seed), [n, t])) as number[][]

const small = [
  [0.3, 0.9, 0.5],
  [0.8, 0.2, 0.6],
  [0.4, 0.4, 0.4],
]

describe('greedyPortfolio', () => {
  it('adds the candidate that lowers the portfolio loss most, as a plain loop does', () => {
    const table = randomTable(1, 12, 5)
    const result = greedyPortfolio(table, 5)
    const order: number[] = []
    for (let s = 0; s < 5; s++) {
      let best = -1
      let bestLoss = Number.POSITIVE_INFINITY
      for (let c = 0; c < 12; c++) {
        if (order.includes(c)) continue
        const l = loss(table, [...order, c])
        if (l < bestLoss) {
          bestLoss = l
          best = c
        }
      }
      order.push(best)
    }
    expect(result.order).toEqual(order)
    toFlat(result.loss).forEach((l, s) => {
      expect(l).toBeCloseTo(loss(table, order.slice(0, s + 1)), 14)
    })
  })

  it('has a loss that falls with every member and gains that sum to the fall from the largest loss', () => {
    const table = randomTable(2, 20, 6)
    const { loss: l, gain, best } = greedyPortfolio(table, 8)
    const values = toFlat(l)
    values.slice(1).forEach((v, i) => {
      expect(v).toBeLessThanOrEqual((values[i] ?? Number.NaN) + 1e-15)
    })
    const worst = Math.max(...table.flat())
    expect(toFlat(gain).reduce((a, b) => a + b, 0)).toBeCloseTo(worst - (values.at(-1) ?? 0), 12)
    expect(best.shape).toEqual([8, 6])
    expect(toFlat(gain).every((g) => g >= -1e-15)).toBe(true)
  })

  it('finds the optimal subset by looking at every one, no worse than the greedy order and equal to the plain search', () => {
    const table = randomTable(3, 9, 4)
    for (const k of [1, 2, 3]) {
      const exhaustive = greedyPortfolio(table, k, { exhaustive: true })
      const greedy = greedyPortfolio(table, k)
      let optimum = Number.POSITIVE_INFINITY
      for (const subset of subsets(9, k)) optimum = Math.min(optimum, loss(table, subset))
      expect(toFlat(exhaustive.loss).at(-1)).toBeCloseTo(optimum, 14)
      expect(toFlat(exhaustive.loss).at(-1) ?? 0).toBeLessThanOrEqual((toFlat(greedy.loss).at(-1) ?? 0) + 1e-14)
      expect([...exhaustive.order].sort((a, b) => a - b)).toHaveLength(k)
    }
  })

  it('beats the best single candidate by a diverse pair where greedy and exhaustive both find it', () => {
    // Two specialists, each good on half of the tasks, and one mediocre candidate good on none.
    const table = [
      [0.1, 0.1, 0.9, 0.9],
      [0.9, 0.9, 0.1, 0.1],
      [0.45, 0.45, 0.45, 0.45],
    ]
    const one = greedyPortfolio(table, 1)
    expect(one.order).toEqual([2])
    const pair = greedyPortfolio(table, 2)
    expect(pair.order).toEqual([2, 0])
    expect(toFlat(pair.loss)[1]).toBeCloseTo(0.275, 14)
    const optimum = greedyPortfolio(table, 2, { exhaustive: true })
    expect([...optimum.order].sort()).toEqual([0, 1])
    expect(toFlat(optimum.loss)[1]).toBeCloseTo(0.1, 14)
  })

  it('refuses a table that is not a matrix, a loss that is not finite, a size outside the candidates and too many subsets', () => {
    expect(() => greedyPortfolio([1, 2, 3], 1)).toThrow(expect.objectContaining({ code: 'shape' }))
    expect(() => greedyPortfolio([[1, Number.NaN]], 1)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => greedyPortfolio(small, 0)).toThrow(OmaiError)
    expect(() => greedyPortfolio(small, 4)).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => greedyPortfolio(randomTable(4, 60, 3), 6, { exhaustive: true })).toThrow(
      expect.objectContaining({ code: 'value' }),
    )
  })
})

describe('portfolioLoss', () => {
  it('is the mean over tasks of the best member and says which member covers each task', () => {
    const table = randomTable(5, 10, 5)
    const result = portfolioLoss(table, [7, 2, 4])
    expect(result.loss).toBeCloseTo(loss(table, [7, 2, 4]), 14)
    toFlat(result.perTask).forEach((v, j) => {
      expect(v).toBeCloseTo(Math.min(...[7, 2, 4].map((i) => table[i]?.[j] ?? 0)), 14)
    })
    result.cover.forEach((m, j) => {
      expect(table[[7, 2, 4][m] as number]?.[j]).toBeCloseTo(toFlat(result.perTask)[j] ?? Number.NaN, 14)
    })
    expect(() => portfolioLoss(table, [])).toThrow(expect.objectContaining({ code: 'value' }))
    expect(() => portfolioLoss(table, [10])).toThrow(expect.objectContaining({ code: 'value' }))
  })
})

describe('leaveOneTaskOut', () => {
  it('builds each portfolio on the other tasks and scores it on the one left out', () => {
    const table = randomTable(6, 15, 4)
    const result = leaveOneTaskOut(table, 3)
    for (let held = 0; held < 4; held++) {
      const others = table.map((row) => row.filter((_, j) => j !== held))
      const order = greedyPortfolio(others, 3).order
      expect(result.order[held]).toEqual(order)
      order.forEach((_, s) => {
        const expected = Math.min(...order.slice(0, s + 1).map((i) => table[i]?.[held] ?? 0))
        expect(toArray(result.loss as Tensor)).toBeDefined()
        expect((toArray(result.loss) as number[][])[held]?.[s]).toBeCloseTo(expected, 14)
      })
    }
    const rows = toArray(result.loss) as number[][]
    toFlat(result.mean).forEach((m, s) => {
      expect(m).toBeCloseTo(rows.reduce((a, row) => a + (row[s] ?? 0), 0) / 4, 14)
    })
  })

  it('has the held-out losses worked by hand for a small table, and refuses a table of one task', () => {
    const result = leaveOneTaskOut(small, 2)
    expect(toFlat(result.mean)[0]).toBeCloseTo(0.7, 14)
    expect(toFlat(result.mean)[1]).toBeCloseTo(0.4, 14)
    expect(() => leaveOneTaskOut([[1], [2]], 1)).toThrow(expect.objectContaining({ code: 'shape' }))
  })
})

describe('averageRank', () => {
  it('orders the candidates by their mean rank, ties sharing the mean of their positions', () => {
    const rank = averageRank(small)
    expect(toFlat(rank.rank)).toEqual([2, 7 / 3, 5 / 3])
    expect(rank.order).toEqual([2, 0, 1])
    const tied = averageRank([
      [1, 5],
      [1, 6],
      [2, 1],
    ])
    expect(toArray(tied.ranks)).toEqual([
      [1.5, 2],
      [1.5, 3],
      [3, 1],
    ])
    // Mean ranks 1.75, 2.25 and 2.
    expect(tied.order).toEqual([0, 2, 1])
  })
})

describe('greedyPortfolioAlgorithm', () => {
  it('takes the steps of greedyPortfolio and logs the member, loss, gain, scores, best loss and cover of each', () => {
    const table = randomTable(7, 14, 5)
    const reference = greedyPortfolio(table, 4)
    const run = runAlgorithm(greedyPortfolioAlgorithm(table, { size: 4 }), { maxSteps: 10 })
    expect(run.state.order).toEqual([...reference.order])
    expect(run.state.loss).toBeCloseTo(toFlat(reference.loss).at(-1) ?? Number.NaN, 14)
    expect(toFlat(run.state.best)).toEqual(toFlat(reference.best).slice(-5))
    // Cover: each task's best is the row that holds it.
    toFlat(run.state.cover).forEach((c, j) => {
      expect(table[c]?.[j]).toBeCloseTo(toFlat(run.state.best)[j] ?? Number.NaN, 14)
    })
  })

  it('refuses a size outside the candidates and stops after its size', () => {
    expect(() => greedyPortfolioAlgorithm(small, { size: 9 })).toThrow(expect.objectContaining({ code: 'value' }))
    expect(runAlgorithm(greedyPortfolioAlgorithm(small, { size: 3 }), { maxSteps: 50 }).state.step).toBe(3)
  })
})
