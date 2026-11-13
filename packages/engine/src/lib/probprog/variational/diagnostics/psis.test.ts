import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { key, uniform } from '../../../random/index.ts'
import { paretoSmoothedWeights } from '../../../sampling/index.ts'
import { log, mul, sub } from '../../../tensor/index.ts'
import { observe, sample } from '../../primitives.ts'
import { autoDelta, autoNormal } from '../guides/guides.ts'
import { guideRatios } from './guide-ratios.ts'
import { khatLevel, psisKhat, psisOfRatios } from './psis.ts'

// m ~ N(0, 1), y = 2 | m ~ N(m, 1): the posterior is N(1, 1/2).
const model = (): void => {
  const m = sample('m', normal(0, 1))
  observe('y', normal(m, 1), 2)
}
const guide = autoNormal(model)
const at = (scale: number, loc = 1): Record<string, number> => ({ m_auto_loc: loc, m_auto_scale: scale })

describe('khatLevel', () => {
  it('reads the thresholds of Yao et al.', () => {
    expect([0.49, 0.5, 0.7, 0.71, 3, Number.NaN].map(khatLevel)).toEqual(['good', 'ok', 'ok', 'bad', 'bad', 'bad'])
  })
})

describe('psisOfRatios', () => {
  // Importance ratios whose tail is Pareto with shape xi have log ratios -xi log(u), u uniform: k-hat estimates xi.
  it.each([0.3, 0.6, 0.9])('recovers the shape %s of a Pareto tail of the ratios', (xi) => {
    const lr = mul(log(uniform(key(11), [4000])), -xi)
    const r = psisOfRatios(lr, {})
    expect(Math.abs(r.khat - xi)).toBeLessThan(0.2)
    expect(r.draws).toBe(4000)
    expect(r.level).toBe(khatLevel(r.khat))
  })

  it('needs 25 draws', () => {
    expect(() => psisOfRatios([0, 1, 2], {})).toThrow(/at least 25/)
  })

  it('calls ratios of astronomical size bad, even when they are equal (a fit that blew up)', () => {
    const r = psisOfRatios(sub(mul(log(uniform(key(0), [60])), 0), 3e12), {})
    expect(r.level).toBe('bad')
    expect(r.interpretation).toMatch(/numerical range/)
  })

  it('counts ratios that are not finite and reads no finite ratio as a bad guide', () => {
    const none = psisOfRatios(mul(log(uniform(key(0), [30])), Number.POSITIVE_INFINITY), {})
    expect(none.khat).toBe(Number.POSITIVE_INFINITY)
    expect(none.level).toBe('bad')
    expect(none.nonFinite).toBe(30)
  })
})

describe('psisKhat', () => {
  it('is zero and good for the exact guide, with no correction to its moments', () => {
    const r = psisKhat(guide, model, { params: at(Math.SQRT1_2), key: key(0), draws: 300 })
    expect(r.khat).toBe(0)
    expect(r.level).toBe('good')
    expect(r.ess).toBe(300)
    const m = r.moments?.[0]
    expect(m?.name).toBe('m')
    expect(m?.sdRatio).toBeCloseTo(1, 10)
    expect(m?.meanShift).toBeCloseTo(0, 10)
  })

  it('is the k-hat of the library PSIS fit to the same log ratios', () => {
    const options = { params: at(0.4), key: key(2), draws: 1000 }
    const direct = paretoSmoothedWeights(guideRatios(guide, model, options).logRatios).paretoK
    expect(psisKhat(guide, model, options).khat).toBe(direct)
  })

  it('flags a guide that is too narrow and says so', () => {
    const r = psisKhat(guide, model, { params: at(0.3), key: key(0), draws: 1000 })
    expect(r.level).toBe('bad')
    expect(r.reliable).toBe(false)
    expect(r.interpretation).toMatch(/not a reliable approximation/)
    expect(r.essFraction).toBeLessThan(0.5)
  })

  it('does not flag a guide that is too wide, and its corrected moments match the exact posterior N(1, 1/2)', () => {
    const r = psisKhat(guide, model, { params: at(1.5), key: key(0), draws: 4000 })
    expect(r.level).toBe('good')
    const m = r.moments?.[0]
    expect(m?.guideSd).toBeCloseTo(1.5, 1)
    expect(Math.abs((m?.mean ?? 0) - 1)).toBeLessThan(0.05)
    expect(Math.abs((m?.sd ?? 0) - Math.SQRT1_2)).toBeLessThan(0.04)
    expect(m?.sdRatio).toBeLessThan(0.55)
  })

  it('corrects the mean of a shifted guide towards the exact posterior mean', () => {
    const r = psisKhat(guide, model, { params: at(Math.SQRT1_2, 1.6), key: key(0), draws: 4000 })
    const m = r.moments?.[0]
    expect(Math.abs((m?.guideMean ?? 0) - 1.6)).toBeLessThan(0.05)
    expect(Math.abs((m?.mean ?? 0) - 1)).toBeLessThan(0.1)
    expect(m?.meanShift).toBeLessThan(-0.5)
  })

  it('leaves out the moments when asked', () => {
    expect(psisKhat(guide, model, { params: at(1.5), key: key(0), draws: 100, moments: false }).moments).toBeUndefined()
  })

  it('calls a point mass bad: it has no density to weight by', () => {
    const r = psisKhat(autoDelta(model), model, { params: { m_auto_loc: 1 }, key: key(0), draws: 50 })
    expect(r.level).toBe('bad')
    expect(r.interpretation).toMatch(/point mass/)
  })
})
