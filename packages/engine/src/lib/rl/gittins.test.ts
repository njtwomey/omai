import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import { observedRun } from '../trace/index.ts'
import { gittinsAlgorithm, gittinsChannels, gittinsIndex } from './gittins.ts'

describe('Gittins index', () => {
  it('matches the published table at discount 0.9', () => {
    // Gittins, Glazebrook and Weber (2011), the Bernoulli table.
    expect(gittinsIndex(1, 1)).toBeCloseTo(0.7029, 3)
    expect(gittinsIndex(2, 1)).toBeCloseTo(0.8001, 3)
    expect(gittinsIndex(1, 2)).toBeCloseTo(0.5001, 3)
  })

  it('is the posterior mean for a player who discounts everything, and grows with patience', () => {
    expect(gittinsIndex(3, 1, { discount: 0 })).toBeCloseTo(0.75, 5)
    expect(gittinsIndex(1, 1, { discount: 0.95 })).toBeGreaterThan(gittinsIndex(1, 1, { discount: 0.9 }))
  })

  it('records each bisection with the states the arm is still played in', () => {
    const run = observedRun(gittinsAlgorithm(1, 1), gittinsChannels, { width: true, playing: true }, { maxSteps: 40 })
    const width = toFlat(run.observed.width.values)
    for (const [i, w] of width.entries()) if (i > 0) expect(w).toBeCloseTo((width[i - 1] as number) / 2, 12)
    const last = run.observed.playing.values.at(-1)
    expect(last?.shape).toEqual([20, 20])
    // After many failures and no success the arm is dropped.
    expect(toFlat(last as never)[19]).toBe(0)
  })

  it('refuses a discount of one', () => {
    expect(() => gittinsIndex(1, 1, { discount: 1 })).toThrow(/discount/)
  })
})
