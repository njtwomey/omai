import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { observe, sample } from '../../primitives.ts'
import { autoDelta, autoNormal } from '../guides/guides.ts'
import { boundOfRatios, importanceBound } from './importance-bound.ts'

// m ~ N(0, 1), y = 2 | m ~ N(m, 1): the posterior is N(1, 1/2) and log p(y) = log N(2; 0, 2).
const model = (): void => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
const guide = autoNormal(model)
const LOG_EVIDENCE = -0.5 * Math.log(4 * Math.PI) - 1
// KL(q || p) of two normals, the exact gap of the ELBO for q = N(loc, scale^2) and p = N(1, 1/2).
const kl = (loc: number, scale: number): number =>
  Math.log(Math.SQRT1_2 / scale) + (scale ** 2 + (loc - 1) ** 2) / (2 * 0.5) - 0.5

describe('boundOfRatios', () => {
  it('has the ELBO equal to the evidence when the ratios do not vary', () => {
    const b = boundOfRatios([-3, -3, -3, -3])
    expect(b.logEvidence.value).toBeCloseTo(-3, 12)
    expect(b.elbo.value).toBe(-3)
    expect(b.gap).toBeCloseTo(0, 12)
    expect(b.ess).toBeCloseTo(4, 10)
  })

  it('has the log mean of the weights as the evidence and the mean log weight as the ELBO (Jensen: gap at least 0)', () => {
    const b = boundOfRatios([0, Math.log(3)])
    expect(b.logEvidence.value).toBeCloseTo(Math.log(2), 12)
    expect(b.elbo.value).toBeCloseTo(0.5 * Math.log(3), 12)
    expect(b.gap).toBeGreaterThan(0)
  })
})

describe('importanceBound', () => {
  it('gives the closed-form evidence and no gap for the exact guide', () => {
    const b = importanceBound(guide, model, {
      params: { m_auto_loc: 1, m_auto_scale: Math.SQRT1_2 },
      key: key(0),
      draws: 100,
    })
    expect(b.logEvidence.value).toBeCloseTo(LOG_EVIDENCE, 10)
    expect(b.elbo.value).toBeCloseTo(LOG_EVIDENCE, 10)
    expect(b.gap).toBeCloseTo(0, 10)
    expect(b.reliable).toBe(true)
  })

  it('estimates the evidence and an ELBO below it by KL(q || p) for a wide guide', () => {
    const b = importanceBound(guide, model, { params: { m_auto_loc: 1, m_auto_scale: 1.5 }, key: key(0), draws: 4000 })
    expect(Math.abs(b.logEvidence.value - LOG_EVIDENCE)).toBeLessThan(0.03)
    const exactElbo = LOG_EVIDENCE - kl(1, 1.5)
    expect(Math.abs(b.elbo.value - exactElbo)).toBeLessThan(4 * (b.elbo.standardError ?? 0))
    expect(b.gap).toBeGreaterThan(0.8)
    expect(b.interpretation).toMatch(/nats below/)
  })

  it('puts the ELBO below the evidence by about KL(q || p) for a shifted guide, and says when k-hat makes the estimate unreliable', () => {
    const b = importanceBound(guide, model, { params: { m_auto_loc: 1, m_auto_scale: 0.3 }, key: key(0), draws: 2000 })
    const exactElbo = LOG_EVIDENCE - kl(1, 0.3)
    expect(Math.abs(b.elbo.value - exactElbo)).toBeLessThan(4 * (b.elbo.standardError ?? 0))
    expect(b.reliable).toBe(false)
    expect(b.interpretation).toMatch(/unreliable/)
  })

  it('has no bound for a point mass', () => {
    const b = importanceBound(autoDelta(model), model, { params: { m_auto_loc: 1 }, key: key(0), draws: 20 })
    expect(Number.isNaN(b.gap)).toBe(true)
    expect(b.interpretation).toMatch(/point mass/)
  })
})
