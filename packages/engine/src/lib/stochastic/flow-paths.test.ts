import { describe, expect, it } from 'vitest'
import * as D from './index.ts'

const centred = (f: (t: number) => number, t: number): number => {
  const h = 1e-5
  return (f(t + h) - f(t - h)) / (2 * h)
}

describe('flowPathCoefficients', () => {
  it('runs the linear path from noise to data, and sigmaMin leaves noise at its end', () => {
    const c = D.flowPathCoefficients('linear')
    expect([c.noise(0), c.data(0), c.noise(1), c.data(1)]).toEqual([1, 0, 0, 1])
    expect([c.dNoise(0.3), c.dData(0.3)]).toEqual([-1, 1])
    const s = D.flowPathCoefficients('linear', { sigmaMin: 0.1 })
    expect(s.noise(1)).toBeCloseTo(0.1, 15)
    expect(s.dNoise(0.5)).toBeCloseTo(-0.9, 15)
  })

  it('keeps the trigonometric path on the unit circle, so its coefficients are variance preserving', () => {
    const c = D.flowPathCoefficients('trigonometric')
    for (const t of [0, 0.1, 0.5, 0.9, 1]) expect(c.noise(t) ** 2 + c.data(t) ** 2).toBeCloseTo(1, 14)
    expect(c.data(0.5)).toBeCloseTo(Math.SQRT1_2, 14)
  })

  it('has derivatives that match central differences for every path, schedules included', () => {
    const paths = [
      D.flowPathCoefficients('linear', { sigmaMin: 0.05 }),
      D.flowPathCoefficients('trigonometric'),
      D.flowPathCoefficients(D.linearSchedule()),
      D.flowPathCoefficients(D.cosineSchedule()),
    ]
    for (const c of paths)
      for (const t of [0.15, 0.5, 0.85]) {
        expect(c.dNoise(t)).toBeCloseTo(centred(c.noise, t), 5)
        expect(c.dData(t)).toBeCloseTo(centred(c.data, t), 5)
      }
  })

  it('reads a diffusion schedule backwards: pure noise at t = 0, almost clean data at t = 1', () => {
    const schedule = D.linearSchedule()
    const c = D.flowPathCoefficients(schedule)
    expect(c.noise(0)).toBeCloseTo(schedule.sigma(schedule.tMax), 15)
    expect(c.data(0)).toBeCloseTo(schedule.alpha(schedule.tMax), 15)
    expect(c.data(1)).toBeCloseTo(schedule.alpha(schedule.tMin), 15)
    expect(c.noise(1)).toBeLessThan(0.05)
    for (const t of [0, 0.3, 0.7, 1]) expect(c.noise(t) ** 2 + c.data(t) ** 2).toBeCloseTo(1, 12)
    // Times outside [0, 1] are held at the ends.
    expect(c.noise(-1)).toBe(c.noise(0))
    expect(c.data(2)).toBe(c.data(1))
  })
})
