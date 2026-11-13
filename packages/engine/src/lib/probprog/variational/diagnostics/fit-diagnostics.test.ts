import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { observe, sample } from '../../primitives.ts'
import { autoDelta, autoNormal } from '../guides/guides.ts'
import { autoMixtureNormal } from '../guides/guides-mixture.ts'
import { diagnoseGuide, diagnosticsJson } from './fit-diagnostics.ts'

// m ~ N(0, 1), y = 2 | m ~ N(m, 1): the posterior is N(1, 1/2).
const model = (): void => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
const guide = autoNormal(model)
const at = (scale: number, loc = 1): Record<string, number> => ({ m_auto_loc: loc, m_auto_scale: scale })

describe('diagnoseGuide', () => {
  it('passes the exact guide with a verdict that says it matches', () => {
    const d = diagnoseGuide(guide, model, { params: at(Math.SQRT1_2), key: key(0), draws: 200 })
    expect(d.flagged).toBe(false)
    expect(d.warned).toBe(false)
    expect(d.verdict).toMatch(/matches the posterior well/)
    expect(d.maxSdRatio).toBeCloseTo(1, 10)
  })

  it('flags a guide that is too narrow, with the sd ratio, the gap and the verdict', () => {
    const d = diagnoseGuide(guide, model, { params: at(0.3), key: key(0), draws: 1000 })
    expect(d.flagged).toBe(true)
    expect(d.maxSdRatio).toBeGreaterThan(1.5)
    expect(d.bound.gap).toBeGreaterThan(0.2)
    expect(d.verdict).toMatch(/not a reliable approximation/)
  })

  it('does not flag a guide that is too wide by k-hat but says it is too wide', () => {
    const d = diagnoseGuide(guide, model, { params: at(1.5), key: key(0), draws: 2000 })
    expect(d.flagged).toBe(false)
    expect(d.warned).toBe(true)
    expect(d.minSdRatio).toBeLessThan(0.55)
    expect(d.verdict).toMatch(/passes the k-hat check but is imperfect.*too wide/)
  })

  it('names a mean that the importance correction moves', () => {
    const d = diagnoseGuide(guide, model, { params: at(Math.SQRT1_2, 1.5), key: key(0), draws: 2000 })
    expect(d.verdict).toMatch(/a mean is off by/)
  })

  it('flags a point mass', () => {
    const d = diagnoseGuide(autoDelta(model), model, { params: { m_auto_loc: 1 }, key: key(0), draws: 30 })
    expect(d.flagged).toBe(true)
    expect(d.psis.interpretation).toMatch(/point mass/)
  })

  it('reads a mixture guide through its marginal: the evidence estimate has no ln K excess', () => {
    // Two components at the posterior's own mean and sd (a mixture that equals N(1, 1/2) only roughly): the evidence
    // estimate of an augmented ratio would exceed the truth by ln 2, the marginal one does not.
    const params = { auto_logits: [0, 0], auto_locs: [[0.5], [1.5]], auto_scales: [[0.6], [0.6]] }
    const d = diagnoseGuide(autoMixtureNormal(model, { components: 2 }), model, { params, key: key(0), draws: 4000 })
    const exact = -0.5 * Math.log(4 * Math.PI) - 1
    expect(d.bound.logEvidence.value).toBeLessThan(exact + 0.1)
    expect(d.bound.logEvidence.value).toBeGreaterThan(exact - 0.5)
  })
})

describe('diagnosticsJson', () => {
  it('is JSON with the level, the verdict and a null for a number that is not finite', () => {
    const j = diagnosticsJson(
      diagnoseGuide(autoDelta(model), model, { params: { m_auto_loc: 1 }, key: key(0), draws: 30 }),
    )
    expect(j['khatLevel']).toBe('bad')
    expect(j['khat']).toBeNull()
    expect(j['gap']).toBeNull()
    expect(JSON.parse(JSON.stringify(j))).toEqual(j)
  })
})
