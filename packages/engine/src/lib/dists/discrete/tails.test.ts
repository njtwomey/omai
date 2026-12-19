import { describe, expect, it } from 'vitest'
import { key } from '../../random/index.ts'
import { abs, div, item, max, searchsorted, sort, sub, toFlat } from '../../tensor/index.ts'
import type { Distribution } from '../distribution.ts'
import { betaNegativeBinomial, yuleSimon, zipf } from './tails.ts'

/** The largest gap between the empirical and the exact distribution function, at the values drawn, times sqrt(n). */
function ksScaled(law: Distribution, seed: number, n: number): number {
  const drawn = sort(law.sample(key(seed), [n]))
  const ecdf = div(searchsorted(drawn, drawn, 'right'), n)
  return item(max(abs(sub(ecdf, law.cdf(drawn))))) * Math.sqrt(n)
}

describe('the count laws with a power tail, far out and near their bounds', () => {
  it('betaNegativeBinomial: the log pmf at huge counts and the entropy (mpmath at 50 digits)', () => {
    const law = betaNegativeBinomial(0.5, 0.5, 2)
    const lp = toFlat(law.logProb([1e3, 1e10, 1e20, 1e30]))
    const truth = [-11.223802936507152, -35.398823410499666, -69.93759980519785, -104.47637620010853]
    for (const [i, v] of truth.entries()) expect(lp[i]).toBeCloseTo(v, 9)
    // The entropy integrates that tail (it was 113,120 when the log pmf lost its figures far out).
    expect(item(law.entropy())).toBeCloseTo(3.34643, 4)
  })

  it('zipf near a = 1: the sampler follows the law past 2^53', () => {
    // 1.95 is the 0.001 level of the Kolmogorov statistic (conservative for a count law).
    for (const seed of [3, 4]) expect(ksScaled(zipf(1.05), seed, 4000)).toBeLessThan(1.95)
  })

  it('yuleSimon near its bound: the sampler follows the law', () => {
    for (const seed of [3, 4]) expect(ksScaled(yuleSimon(0.1), seed, 4000)).toBeLessThan(1.95)
  })

  it('zipf away from the bound still samples its law', () => {
    expect(ksScaled(zipf(2), 5, 4000)).toBeLessThan(1.95)
  })
})
