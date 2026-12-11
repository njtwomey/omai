import { describe, expect, it } from 'vitest'
import { tensor, toArray, toFlat } from '../tensor/index.ts'
import * as D from './index.ts'

const linear = D.linearSchedule()
/** The log-SNR a schedule reaches over its time range, from the pure noise end to the data end. */
const range = (s: D.NoiseSchedule): number[] => {
  const [lo, hi] = [s.logSnr(s.tMax), s.logSnr(s.tMin)]
  return [lo + 0.5, lo + 0.3 * (hi - lo), 0.5 * (lo + hi), lo + 0.8 * (hi - lo), hi - 0.5]
}

describe('lossWeightDensity', () => {
  it('is flat for the ELBO weighting under uniform time: every log-SNR counts the same', () => {
    for (const s of [linear, D.cosineSchedule(), D.sigmoidSchedule()]) {
      const w = Array.from(toFlat(D.lossWeightDensity(s, 'elbo', range(s))))
      for (const v of w) expect(v).toBeCloseTo(1 / (2 * (s.tMax - s.tMin)), 8)
    }
  })

  it('is the density of lambda for the epsilon loss: 1 / (|dlambda/dt| (tMax - tMin)) with the slope by finite differences', () => {
    for (const s of [linear, D.cosineSchedule()]) {
      for (const lambda of range(s)) {
        const t = D.timeAtLogSnr(s, lambda)
        const h = 1e-6
        const slope = Math.abs((s.logSnr(t + h) - s.logSnr(t - h)) / (2 * h))
        const got = toFlat(D.lossWeightDensity(s, 'simple', [lambda]))[0] as number
        expect(got / (1 / (slope * (s.tMax - s.tMin)))).toBeCloseTo(1, 5)
      }
    }
  })

  it('weights the epsilon error by the clean-sample weight times e^(-lambda) for any weighting', () => {
    const s = D.cosineSchedule()
    for (const weighting of ['uniform', 'snr-plus-one', 'truncated-snr', 'min-snr'] as const) {
      for (const lambda of range(s)) {
        const t = D.timeAtLogSnr(s, lambda)
        const simple = toFlat(D.lossWeightDensity(s, 'simple', [lambda]))[0] as number
        const got = toFlat(D.lossWeightDensity(s, weighting, [lambda]))[0] as number
        // simple has w = SNR, so e^(-lambda) w = 1 and the density alone is left.
        expect(got / simple / (D.x0ErrorWeight(s, t, weighting) * Math.exp(-lambda))).toBeCloseTo(1, 8)
      }
    }
  })

  it('draws EDM levels log-normally: the density of ln sigma is a normal in -lambda / 2, halved', () => {
    const edm = D.edmSchedule()
    const [mean, sd] = [-1.2, 1.2]
    for (const lambda of [-4, -1, 0, 2, 5]) {
      const sigma = Math.exp(-lambda / 2)
      const normal = Math.exp(-0.5 * ((Math.log(sigma) - mean) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI))
      const want = D.x0ErrorWeight(edm, sigma, 'edm') * Math.exp(-lambda) * normal * 0.5
      const got = toFlat(
        D.lossWeightDensity(edm, 'edm', [lambda], { sampling: { logNormal: [mean, sd] } }),
      )[0] as number
      expect(got / want).toBeCloseTo(1, 9)
    }
  })

  it('is zero outside the levels the schedule covers, and keeps the shape of the grid', () => {
    const [lo, hi] = [linear.logSnr(linear.tMax), linear.logSnr(linear.tMin)]
    const w = toArray(
      D.lossWeightDensity(linear, 'simple', [
        [lo - 1, 0],
        [hi + 1, 1],
      ]),
    ) as number[][]
    expect(w[0]?.[0]).toBe(0)
    expect(w[1]?.[0]).toBe(0)
    expect(w[0]?.[1]).toBeGreaterThan(0)
    expect(D.lossWeightDensity(linear, 'simple', tensor([[0, 1, 2]])).shape).toEqual([1, 3])
  })

  it('scales to a peak of one', () => {
    const grid = Array.from(toFlat(D.lossWeightDensity(linear, 'min-snr', range(linear), { normalise: true })))
    expect(Math.max(...grid)).toBe(1)
  })
})
