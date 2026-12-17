// A count that a routine works up to is refused when it could not be reached or would answer with nothing: a step of zero
// resamples never advanced, an infinite number of simulations never returned, and ransac with a stop probability above 1
// ended after one trial as converged.

import { describe, expect, it } from 'vitest'
import { key, uniform } from '../random/index.ts'
import { arange } from '../tensor/index.ts'
import { distanceCorrelation } from './correlation.ts'
import { switchbackAnalysis } from './experiments.ts'
import { simulatePower } from './power.ts'
import { bootstrap, meanDifference, monteCarloTest, permutationTest } from './resampling.ts'
import { ransac } from './robust.ts'
import { bayesianAbTest } from './tests/bayesian.ts'
import { lilliefors } from './tests/distribution.ts'
import { mmdTest, permutationNullAlgorithm } from './tests/kernel.ts'

const x = [0.1, 1.3, 0.4, 2.2, 0.9, 1.7]
const y = [1.1, 2.3, 1.4, 3.2, 1.9, 2.7]
const mean = (v: Float64Array): number => v.reduce((a, b) => a + b, 0) / v.length
const none = [0, -1, 2.5, Number.NaN, Number.NEGATIVE_INFINITY]

describe('resample counts', () => {
  const calls: Readonly<Record<string, (n: number) => unknown>> = {
    'permutationTest nResamples': (n) => permutationTest([x, y], meanDifference, { nResamples: n }),
    'bootstrap nResamples': (n) => bootstrap([x], mean, { nResamples: n }),
    'monteCarloTest nResamples': (n) => monteCarloTest([x], (_k, size) => arange(size).data, mean, { nResamples: n }),
    'mmdTest nResamples': (n) => mmdTest(x, y, { nResamples: n }),
    'lilliefors nResamples': (n) => lilliefors(x, { nResamples: n }),
    'simulatePower nSimulations': (n) =>
      simulatePower((k) => uniform(k, [1]).data[0] ?? 0, { nSimulations: n, seed: 0 }),
    'distanceCorrelation nResamples': (n) => distanceCorrelation(x, y, { nResamples: n, seed: 0 }),
    'bayesianAbTest nDraws': (n) => bayesianAbTest(3, 10, 5, 10, { nDraws: n }),
    'switchbackAnalysis nPermutations': (n) =>
      switchbackAnalysis([...x, 1.2, 0.3], [0, 0, 1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 2, 2, 3, 3], {
        nPermutations: n,
        key: key(0),
      }),
  }

  it.each(Object.entries(calls))('%s is a positive integer', (_name, call) => {
    for (const n of none) expect(() => call(n)).toThrow(/positive integer/)
  })

  it('refuses a number that would never be reached', () => {
    const inf = Number.POSITIVE_INFINITY
    for (const name of ['bootstrap nResamples', 'monteCarloTest nResamples', 'mmdTest nResamples'])
      expect(() => calls[name]?.(inf)).toThrow(/positive integer/)
    expect(() => calls['lilliefors nResamples']?.(inf)).toThrow(/positive integer/)
    expect(() => calls['simulatePower nSimulations']?.(inf)).toThrow(/positive integer/)
  })

  it('takes an infinite number of permutations for the exact test, as scipy does', () => {
    const r = permutationTest([x, y], meanDifference, { nResamples: Number.POSITIVE_INFINITY })
    expect(r.exact).toBe(true)
    // 12 choose 6 arrangements.
    expect(r.nullDistribution.shape).toEqual([924])
  })

  it('refuses a batch that never advances, and takes an infinite one for all at once', () => {
    const runs: readonly ((batch: number) => unknown)[] = [
      (batch) => permutationTest([x, y], meanDifference, { nResamples: 20, batch }),
      (batch) => bootstrap([x], mean, { nResamples: 20, batch }),
      (batch) => monteCarloTest([x], (_k, size) => arange(size).data, mean, { nResamples: 20, batch }),
      (batch) => permutationNullAlgorithm('demo', 20, 4, () => 0, { batch }),
    ]
    for (const run of runs) {
      for (const batch of none) expect(() => run(batch)).toThrow(/batch must be a positive integer/)
      expect(() => run(Number.POSITIVE_INFINITY)).not.toThrow()
    }
  })
})

describe('ransac stopProbability', () => {
  const model = {
    fit: (rows: readonly number[]): number => rows.reduce((a, b) => a + b, 0) / rows.length,
    residual: (m: number, row: number): number => row - m,
  }

  it('lies in [0, 1]', () => {
    for (const stopProbability of [-0.1, 1.5, Number.POSITIVE_INFINITY, Number.NaN]) {
      expect(() =>
        ransac([1, 1.1, 0.9, 50], model, { minSamples: 1, residualThreshold: 0.5, stopProbability }),
      ).toThrow(/stopProbability/)
    }
  })
})
