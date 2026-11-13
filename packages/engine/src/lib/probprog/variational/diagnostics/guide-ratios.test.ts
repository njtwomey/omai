import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { toFlat } from '../../../tensor/index.ts'
import { observe, sample } from '../../primitives.ts'
import { autoDelta, autoNormal } from '../guides/guides.ts'
import { autoMixtureNormal } from '../guides/guides-mixture.ts'
import { guideRatios } from './guide-ratios.ts'

// m ~ N(0, 1), y = 2 | m ~ N(m, 1): the posterior is N(1, 1/2) and log p(y) = log N(2; 0, 2).
const model = (): void => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
const LOG_EVIDENCE = -0.5 * Math.log(4 * Math.PI) - 1

describe('guideRatios', () => {
  it('has constant log ratios equal to the log evidence for the exact guide', () => {
    const r = guideRatios(autoNormal(model), model, {
      params: { m_auto_loc: 1, m_auto_scale: Math.SQRT1_2 },
      key: key(0),
      draws: 50,
    })
    expect(r.draws).toBe(50)
    expect(r.values['m']?.shape).toEqual([50])
    for (const v of toFlat(r.logRatios)) expect(v).toBeCloseTo(LOG_EVIDENCE, 10)
    expect(r.degenerate).toBe(false)
  })

  it('is reproducible from its key and differs between keys', () => {
    const options = { params: { m_auto_loc: 0, m_auto_scale: 1 }, draws: 20 }
    const a = guideRatios(autoNormal(model), model, { ...options, key: key(3) })
    const b = guideRatios(autoNormal(model), model, { ...options, key: key(3) })
    const c = guideRatios(autoNormal(model), model, { ...options, key: key(4) })
    expect(toFlat(a.logRatios)).toEqual(toFlat(b.logRatios))
    expect(toFlat(a.logRatios)).not.toEqual(toFlat(c.logRatios))
  })

  it('calls a point mass degenerate', () => {
    const r = guideRatios(autoDelta(model), model, { params: { m_auto_loc: 1 }, key: key(0), draws: 10 })
    expect(r.degenerate).toBe(true)
  })

  it('takes q as the marginal over the component of a mixture guide, against the closed-form mixture density', () => {
    const params = { auto_logits: [0, Math.log(3)], auto_locs: [[0.5], [1.5]], auto_scales: [[0.5], [0.8]] }
    const r = guideRatios(autoMixtureNormal(model, { components: 2 }), model, { params, key: key(1), draws: 30 })
    const z = toFlat(r.values['m'] ?? r.logP)
    const c0 = normal(0.5, 0.5)
    const c1 = normal(1.5, 0.8)
    const logQ = toFlat(r.logQ)
    z.forEach((zi, i) => {
      const exact = Math.log(
        0.25 * Math.exp(toFlat(c0.logProb(zi))[0] ?? 0) + 0.75 * Math.exp(toFlat(c1.logProb(zi))[0] ?? 0),
      )
      expect(logQ[i]).toBeCloseTo(exact, 10)
    })
  })

  it('needs at least two draws', () => {
    expect(() => guideRatios(autoNormal(model), model, { params: {}, key: key(0), draws: 1 })).toThrow(/at least 2/)
  })
})
