import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { normal as draw, foldIn, key } from '../../../random/index.ts'
import { item } from '../../../tensor/index.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import { observe, sample } from '../../primitives.ts'
import { svi } from '../engines/svi.ts'
import { variationalSbc } from './vsbc.ts'

// m ~ N(0, 1), y | m ~ N(m, 1): the posterior is N(y / 2, 1 / 2). A fit is a posterior of that form, perhaps wrong.
const simulate = (k: ReturnType<typeof key>): { data: number; truth: Record<string, number> } => {
  const m = item(draw(foldIn(k, 0), []))
  return { data: m + item(draw(foldIn(k, 1), [])), truth: { m } }
}
const fitOf =
  (shift: number, scale: number) =>
  (y: number): Posterior =>
    definePosterior({
      form: 'variational',
      engine: 'test',
      sites: ['m'],
      marginals: { m: normal(y / 2 + shift, Math.SQRT1_2 * scale) },
    })
const run = (shift: number, scale: number) =>
  variationalSbc({
    key: key(5),
    replications: 80,
    numDraws: 19,
    nullSimulations: 300,
    simulate,
    fit: fitOf(shift, scale),
  })

describe('variationalSbc', () => {
  it('passes the exact posterior: uniform and symmetric ranks, a mean probability near one half', () => {
    const r = run(0, 1)
    expect(r.passes).toBe(true)
    expect(r.quantities[0]?.verdict).toBe('calibrated')
    expect(Math.abs((r.quantities[0]?.meanProbability ?? 0) - 0.5)).toBeLessThan(0.07)
    expect(r.verdict).toMatch(/calibrated and symmetric/)
  })

  it('calls a posterior that is too narrow too narrow', () => {
    const q = run(0, 0.35).quantities[0]
    expect(q?.verdict).toBe('too narrow')
    expect(q?.calibration.passes).toBe(false)
  })

  it('calls a posterior that is too wide too wide', () => {
    expect(run(0, 2.5).quantities[0]?.verdict).toBe('too wide')
  })

  it('calls a shifted posterior biased, by the symmetry test', () => {
    const q = run(0.8, 1).quantities[0]
    expect(q?.verdict).toBe('biased')
    expect(q?.symmetry.pValue).toBeLessThan(0.01)
    expect(q?.meanProbability).toBeLessThan(0.4)
  })

  it('names the coordinates of a vector site and needs the simulator to name them', () => {
    const fit = (): Posterior =>
      definePosterior({
        form: 'variational',
        engine: 'test',
        sites: ['v'],
        draws: { v: draw(key(0), [200, 2]) },
      })
    const r = variationalSbc({
      key: key(1),
      replications: 12,
      numDraws: 9,
      nullSimulations: 50,
      simulate: (k) => ({
        data: 0,
        truth: { 'v[0]': item(draw(foldIn(k, 0), [])), 'v[1]': item(draw(foldIn(k, 1), [])) },
      }),
      fit,
    })
    expect(r.quantities.map((q) => q.name)).toEqual(['v[0]', 'v[1]'])
    expect(() =>
      variationalSbc({
        key: key(1),
        replications: 12,
        numDraws: 9,
        simulate: () => ({ data: 0, truth: { w: 0 } }),
        fit,
      }),
    ).toThrow(/no draws of w/)
  })

  it('runs on the posteriors of fitted guides: one SVI fit per simulated data set', () => {
    const r = variationalSbc({
      key: key(2),
      replications: 10,
      numDraws: 19,
      nullSimulations: 50,
      simulate,
      fit: (y, k) =>
        svi(
          () => {
            const m = sample('m', normal(0, 1))
            observe('y', normal(m, 1), y)
          },
          undefined,
          { key: k, numSteps: 150 },
        ).posterior,
    })
    expect(r.quantities.map((q) => q.name)).toEqual(['m'])
    expect(r.quantities[0]?.calibration.ranks).toHaveLength(10)
    expect(['calibrated', 'biased', 'too narrow', 'too wide']).toContain(r.quantities[0]?.verdict)
  })
})
