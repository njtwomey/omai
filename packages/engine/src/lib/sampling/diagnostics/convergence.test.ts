import { describe, expect, it } from 'vitest'
import { quantileOf } from '../../base/index.ts'
import { key, normal } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { ess } from './convergence.ts'
import { eti } from './intervals.ts'

const draws = Array.from(toFlat(normal(key(11), [2, 120])))
const chains = [draws.slice(0, 120), draws.slice(120)]

describe('the quantiles the diagnostics read from the draws', () => {
  it('the tail ESS is the smaller ESS of the indicators below the two quantiles, each read as quantile does', () => {
    for (const prob of [0.05, 0.2] as const) {
      const lower = ess(chains, { method: 'quantile', prob })
      const upper = ess(chains, { method: 'quantile', prob: 1 - prob })
      expect(ess(chains, { method: 'tail', prob })).toBe(Math.min(lower, upper))
    }
    // A pair of probabilities gives the ESS at the two quantiles in the order of the pair.
    const pair = ess(chains, { method: 'tail', prob: [0.1, 0.7] })
    expect(pair).toBe(
      Math.min(ess(chains, { method: 'quantile', prob: 0.1 }), ess(chains, { method: 'quantile', prob: 0.7 })),
    )
  })
  it('the local ESS has the indicator between the numpy quantiles', () => {
    const flat = draws.slice(0, 120)
    const lo = quantileOf(flat, 0.2)
    const hi = quantileOf(flat, 0.6)
    const indicator = flat.map((v) => (lo <= v && v <= hi ? 1 : 0))
    expect(ess(flat, { method: 'local', prob: [0.2, 0.6] })).toBe(ess(indicator, { method: 'mean' }))
  })
  it('the equal-tailed interval is the two numpy quantiles', () => {
    const [low, high] = eti(chains, 0.9)
    expect(low).toBe(quantileOf(draws, 0.05))
    expect(high).toBe(quantileOf(draws, 0.95))
  })
})
