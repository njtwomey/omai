import { describe, expect, it } from 'vitest'
import { chainsFromDraws } from '../chains.ts'
import { ess, rhat } from './convergence.ts'
import { diagnose, summary } from './reports.ts'

// Draws of one coordinate as [chain, draw]: the first on a grid of 0.25 (ties), the second without ties.
const tiedDraws = [
  [0.25, -1.25, -1, 1.75, -0.75, -0.25, -0.25, -0, -0.25, -0.5, -2, 1, -0, 0.25, -0.75, 1.75, -1.75, -1.25, -2, 0.75],
  [-0.25, 1.25, 1.25, 0, 0, 0.75, 2.25, -0.25, 0.5, -0.5, -1.25, 1.25, -0.5, -0.75, 0.75, -0.5, -0.25, 1.5, 0, -1],
  [
    0.75, -0.5, 0.5, 0.5, -1.25, -1.25, -1.75, -1.25, -0.5, 0.5, 0.75, -1, -0.5, 0.5, 0.75, 0.25, 0.25, -0.75, -1.25,
    0.75,
  ],
  [1, 0.5, -1, -0.25, -1.75, 0.75, 1.75, 0.25, 2, 0, -0, 0.75, -0.25, -1.75, -0.25, -0, -0.75, 1.75, -0.25, -1],
]
const plainDraws = [
  [0.5, -0.87, 1.47, -0.49, -3.49, 2.62, -0.22, -1.34, 4.26, 2.8000000000000003, 1.6, 0.77, -2.15, -1.82, -2.24],
  [
    -1.48, 1.02, -3.68, 1.58, 0.77, 2.57, -1.6, 3.16, 1.57, -0.63, -0.6900000000000001, -0.8200000000000001, -5.93,
    -0.73, -4.3500000000000005,
  ],
  [
    -1.27, 1.84, 1.75, 0.14, 2.05, 0.78, -1.61, -0.13, -2.04, 3.0500000000000003, 1.3, 2.95, 0.05, 2.0100000000000002,
    -0.59,
  ],
]

describe('summary', () => {
  it('keeps the values it had before the rank-normalised split draws were shared between R-hat and the bulk ESS', () => {
    expect(summary(tiedDraws)).toEqual([
      {
        name: 'x',
        mean: -0.0625,
        sd: 0.9948443043378283,
        low: -1.75,
        high: 1.75,
        essBulk: 95.09899325143321,
        essTail: 95.30685920577618,
        rhat: 1.0109436767769409,
        mcseMean: 0.09991082607152092,
        mcseSd: 0.05751449499306976,
      },
    ])
    expect(summary(plainDraws, { interval: 'hdi', prob: 0.8, tailProb: 0.1 })).toEqual([
      {
        name: 'x',
        mean: 0.0542222222222222,
        sd: 2.1723913184332235,
        low: -1.82,
        high: 3.16,
        essBulk: 39.558614130459944,
        essTail: 28.013474494706475,
        rhat: 1.0139661361218624,
        mcseMean: 0.3456552540478684,
        mcseSd: 0.1849096802540019,
      },
    ])
  })
  it('gives the R-hat and the ESS of the separate calls, bit for bit', () => {
    for (const draws of [tiedDraws, plainDraws]) {
      const [row] = summary(draws)
      expect(row?.rhat).toBe(rhat(draws))
      expect(row?.essBulk).toBe(ess(draws))
      expect(row?.essTail).toBe(ess(draws, { method: 'tail', prob: 0.05 }))
    }
  })
  it('gives NaN for R-hat of a single chain and still the ESS', () => {
    const [row] = summary(plainDraws[0] as number[])
    expect(row?.rhat).toBeNaN()
    expect(row?.essBulk).toBe(ess(plainDraws[0] as number[]))
  })
})

describe('diagnose', () => {
  // Three coordinates over four chains: the grid draws, the same chains pulled apart by 4 per chain, and their running sums.
  const cumulative = (row: number[]): number[] => {
    let sum = 0
    return row.map((v) => (sum += v))
  }
  const coordinates = [
    tiedDraws,
    tiedDraws.map((row, c) => row.map((v) => v + 4 * c)),
    tiedDraws.map((row) => cumulative(row)),
  ]
  const chains = chainsFromDraws(
    tiedDraws.map((_, c) =>
      (tiedDraws[0] as number[]).map((__, i) => coordinates.map((x) => (x[c] as number[])[i] as number)),
    ),
    { names: ['a', 'b', 'c'] },
  )
  it('flags the coordinates a summary of the same chains rates badly, as it did before the scores were shared', () => {
    const rows = summary(chains)
    expect(rows.map((r) => r.rhat)).toEqual([1.0109436767769409, 2.9525328235301207, 2.074878560737484])
    expect(rows.map((r) => r.essBulk)).toEqual([95.09899325143321, 7.536688673048605, 8.424860399893854])
    expect(rows.map((r) => r.essTail)).toEqual([95.30685920577618, 27.573233001881214, 32.081839274414676])
    const verdict = diagnose(chains, { rhatMax: 1.05, essThreshold: 60 })
    expect(verdict.highRhat).toEqual(['b', 'c'])
    expect(verdict.lowEss).toEqual(['b', 'c'])
    expect(verdict.messages).toEqual(['R-hat above 1.05 for b, c.', 'Effective sample size below 60 for b, c.'])
    expect(diagnose(chains, { essThreshold: 60 }).highRhat).toEqual(['a', 'b', 'c'])
  })
})
