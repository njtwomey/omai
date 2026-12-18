import { describe, expect, it } from 'vitest'
import { categorical, normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { add, mul } from '../../../tensor/index.ts'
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

describe('the ELBO site by site', () => {
  const sum = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0)

  it('adds up to the ELBO of the same draws, data and latents apart', () => {
    const d = diagnoseGuide(guide, model, { params: at(0.3), key: key(0), draws: 500, bySite: true })
    const sites = d.sites ?? []
    expect(sites.map((s) => [s.site, s.observed])).toEqual([
      ['m', false],
      ['y', true],
    ])
    expect(sum(sites.map((s) => s.term))).toBeCloseTo(d.bound.elbo.value, 10)
    // m costs minus its KL from the prior, KL(N(1, 0.09) || N(0, 1)) = 0.5 (0.09 + 1 - 1) - log 0.3; y has its likelihood.
    expect(sites[0]?.term).toBeCloseTo(-(0.5 * 0.09 - Math.log(0.3)), 1)
    expect(sites[1]?.term).toBeCloseTo(-0.5 * Math.log(2 * Math.PI) - 0.5 * (1 + 0.09), 1)
    expect([sites[0]?.logQ === 0, sites[1]?.logQ]).toEqual([false, 0])
  })

  it('is not worked out unless asked, and asking changes nothing else', () => {
    const plain = diagnoseGuide(guide, model, { params: at(0.3), key: key(0), draws: 200 })
    const asked = diagnoseGuide(guide, model, { params: at(0.3), key: key(0), draws: 200, bySite: true })
    expect(plain.sites).toBeUndefined()
    expect(asked.sites).toHaveLength(2)
    expect({ ...asked, sites: undefined }).toEqual({ ...plain, sites: undefined })
    expect(diagnosticsJson(plain)['sites']).toBeUndefined()
  })

  it('keeps the summed-out sites of a mixture together', () => {
    const mixture = (): void => {
      const mu = sample('mu', normal(0, 1))
      const z = sample('z', categorical({ probs: [0.5, 0.5] }), { infer: { enumerate: 'parallel' } })
      observe('y', normal(mul(add(z, 1), mu), 1), 2)
    }
    const d = diagnoseGuide(autoNormal(mixture), mixture, {
      params: { mu_auto_loc: 1, mu_auto_scale: 0.5 },
      key: key(0),
      draws: 200,
      bySite: true,
    })
    const sites = d.sites ?? []
    expect(sites.map((s) => s.site)).toEqual(['mu', '(summed out)'])
    expect(sum(sites.map((s) => s.term))).toBeCloseTo(d.bound.elbo.value, 10)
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
